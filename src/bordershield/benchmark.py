from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from math import ceil

from .records import Settings, utc_now
from .vision import VideoInput, YoloTracker


def checksum(path: str) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nearest_rank(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, ceil(percentile * len(ordered)) - 1)]


def compare_models(video: str, weights: list[str], frames: int = 100, warmup: int = 3,
                   image_size: int = 320, confidence: float = 0.35, device: str = "auto",
                   fps: float | None = None, cpu_threads: int = 2) -> dict:
    import psutil
    import torch

    if frames < 1 or warmup < 0:
        raise ValueError("Frames must be positive and warmup nonnegative")
    process = psutil.Process()
    results = []
    for weight in weights:
        settings = Settings(video, weight, image_size=image_size, confidence=confidence,
                            device=device, fps_override=fps, cpu_threads=cpu_threads)
        source = tracker = None
        try:
            model_load_started = perf_counter()
            tracker = YoloTracker(settings)
            model_load_seconds = perf_counter() - model_load_started
            selected_device = getattr(tracker, "selected_device", "cpu")
            if selected_device != "cpu":
                torch.cuda.reset_peak_memory_stats(selected_device)
            source = VideoInput(video, fps)
            first = source.read()
            if first is None:
                raise ValueError("Empty comparison clip")
            warmup_started = perf_counter()
            for _ in range(warmup):
                tracker.infer(first.image)
            if selected_device != "cpu":
                torch.cuda.synchronize(selected_device)
            warmup_seconds = perf_counter() - warmup_started
            tracker.reset()
            source.close()
            source = VideoInput(video, fps)
            inference_time = 0.0
            frame_times = []
            count = detections = 0
            class_observations = {}
            peak_rss = process.memory_info().rss
            cpu_before = process.cpu_times()
            started = perf_counter()
            while count < frames:
                frame = source.read()
                if frame is None:
                    break
                before = perf_counter()
                observations = tracker.infer(frame.image)
                if selected_device != "cpu":
                    torch.cuda.synchronize(selected_device)
                frame_seconds = perf_counter() - before
                inference_time += frame_seconds
                frame_times.append(frame_seconds)
                detections += len(observations)
                for observation in observations:
                    class_observations[observation.class_name] = (
                        class_observations.get(observation.class_name, 0) + 1
                    )
                count += 1
                peak_rss = max(peak_rss, process.memory_info().rss)
            elapsed = perf_counter() - started
            cuda_memory = None
            if selected_device != "cpu":
                cuda_memory = {
                    "peak_allocated_mb": torch.cuda.max_memory_allocated(selected_device) / 1024**2,
                    "peak_reserved_mb": torch.cuda.max_memory_reserved(selected_device) / 1024**2,
                }
            chunk_size = max(1, count // 4)
            first_quarter_frames = min(count, chunk_size)
            last_quarter_frames = min(count, chunk_size)
            first_quarter_fps = first_quarter_frames / max(sum(frame_times[:chunk_size]), 1e-9)
            last_quarter_fps = last_quarter_frames / max(sum(frame_times[-chunk_size:]), 1e-9)
            cpu_after = process.cpu_times()
            results.append({"weights": str(Path(weight).resolve()), "sha256": checksum(weight),
                            "settings": asdict(settings), "frames": count,
                            "model_load_seconds": model_load_seconds,
                            "warmup_seconds": warmup_seconds,
                            "inference_seconds": inference_time,
                            "inference_fps": count / max(inference_time, 1e-9),
                            "elapsed_seconds": elapsed, "pipeline_fps": count / max(elapsed, 1e-9),
                            "cpu_seconds": cpu_after.user + cpu_after.system - cpu_before.user - cpu_before.system,
                            "peak_process_rss_mb": peak_rss / 1024**2,
                            "cuda_memory": cuda_memory,
                            "frame_latency_ms": {
                                "p50": _nearest_rank(frame_times, 0.50) * 1000,
                                "p95": _nearest_rank(frame_times, 0.95) * 1000,
                                "max": max(frame_times) * 1000,
                            },
                            "first_quarter_fps": first_quarter_fps,
                            "last_quarter_fps": last_quarter_fps,
                            "tracked_observations": detections,
                            "class_observations": dict(sorted(class_observations.items()))})
        finally:
            if source:
                source.close()
            if tracker:
                tracker.close()
    return {"schema_version": 1, "created_at": utc_now(), "video_sha256": checksum(video),
            "warmup_frames": warmup, "results": results,
            "evaluation": "Unlabelled speed/resource smoke check; no accuracy ranking. RSS includes shared process allocations."}
