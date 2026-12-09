import csv
import json
import math
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .dataset_validation import validate_dataset
from .mot20 import _read_ground_truth, _sha256
from .vision import resolve_device

DISTRACTOR_CLASSES = frozenset({2, 6, 7, 8, 12})
SIZE_BINS = (
    ("small_lt_32px", 0.0, 32.0),
    ("medium_32_64px", 32.0, 64.0),
    ("large_ge_64px", 64.0, math.inf),
)
AP_IOU_THRESHOLDS = tuple(0.5 + 0.05 * index for index in range(10))


def _iou(box_a: tuple[float, ...], box_b: tuple[float, ...]) -> float:
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _match_frame(frame: dict, iou_threshold: float, confidence_threshold: float | None = None):
    predictions = [
        prediction for prediction in frame["predictions"]
        if confidence_threshold is None or prediction["score"] >= confidence_threshold
    ]
    predictions.sort(key=lambda prediction: prediction["score"], reverse=True)
    matched_ground_truth: set[int] = set()
    matched = []
    for prediction in predictions:
        candidates = [
            (_iou(prediction["box"], ground_truth["box"]), index)
            for index, ground_truth in enumerate(frame["persons"])
            if index not in matched_ground_truth
        ]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        if best_iou >= iou_threshold:
            matched_ground_truth.add(best_index)
            matched.append({
                "score": prediction["score"],
                "true_positive": True,
                "ignored": False,
                "ground_truth_index": best_index,
            })
            continue
        ignored = any(
            _iou(prediction["box"], ignored_box) >= 0.5
            for ignored_box in frame["ignored"]
        )
        matched.append({
            "score": prediction["score"],
            "true_positive": False,
            "ignored": ignored,
            "ground_truth_index": None,
        })
    return matched, matched_ground_truth


def _average_precision(records: list[dict], ground_truth_count: int) -> float | None:
    if ground_truth_count == 0:
        return None
    records.sort(key=lambda record: record["score"], reverse=True)
    true_positives = false_positives = 0
    points = []
    for record in records:
        if record["ignored"]:
            continue
        if record["true_positive"]:
            true_positives += 1
        else:
            false_positives += 1
        recall = true_positives / ground_truth_count
        precision = true_positives / (true_positives + false_positives)
        points.append((recall, precision))
    return sum(
        max((precision for recall, precision in points if recall >= target), default=0.0)
        for target in (index / 100 for index in range(101))
    ) / 101


def _operating_point(frames: list[dict], confidence_threshold: float) -> dict:
    ground_truth_count = sum(len(frame["persons"]) for frame in frames)
    operating_records = []
    size_counts = {
        name: {"ground_truth": 0, "true_positives": 0}
        for name, _, _ in SIZE_BINS
    }
    for frame in frames:
        for person in frame["persons"]:
            height = person["box"][3] - person["box"][1]
            for name, minimum, maximum in SIZE_BINS:
                if minimum <= height < maximum:
                    size_counts[name]["ground_truth"] += 1
                    break
        matches, _ = _match_frame(frame, 0.5, confidence_threshold)
        operating_records.extend(matches)
        for match in matches:
            if not match["true_positive"]:
                continue
            height = (
                frame["persons"][match["ground_truth_index"]]["box"][3]
                - frame["persons"][match["ground_truth_index"]]["box"][1]
            )
            for name, minimum, maximum in SIZE_BINS:
                if minimum <= height < maximum:
                    size_counts[name]["true_positives"] += 1
                    break

    counted = [record for record in operating_records if not record["ignored"]]
    true_positives = sum(record["true_positive"] for record in counted)
    false_positives = len(counted) - true_positives
    false_negatives = ground_truth_count - true_positives
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else None
    recall = true_positives / ground_truth_count if ground_truth_count else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else 0.0 if precision is not None and recall == 0 else None
    )
    for values in size_counts.values():
        values["recall"] = (
            values["true_positives"] / values["ground_truth"]
            if values["ground_truth"] else None
        )
    return {
        "confidence_threshold": confidence_threshold,
        "iou_threshold": 0.5,
        "ground_truth_persons": ground_truth_count,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "ignored_detections": sum(record["ignored"] for record in operating_records),
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "person_recall_by_box_height_px": size_counts,
    }


def detection_metrics(frames: list[dict], confidence_threshold: float = 0.35) -> dict:
    selected = _operating_point(frames, confidence_threshold)
    thresholds = (0.05, 0.10, 0.20, 0.35, 0.50)
    confidence_sweep = {
        f"{threshold:.2f}": _operating_point(frames, threshold)
        for threshold in thresholds if threshold != confidence_threshold
    }
    if confidence_threshold in thresholds:
        confidence_sweep[f"{confidence_threshold:.2f}"] = selected
    ground_truth_count = sum(len(frame["persons"]) for frame in frames)
    aps = {}
    for threshold in AP_IOU_THRESHOLDS:
        records = []
        for frame in frames:
            matches, _ = _match_frame(frame, threshold)
            records.extend(matches)
        aps[f"{threshold:.2f}"] = _average_precision(records, ground_truth_count)
    valid_aps = [value for value in aps.values() if value is not None]
    return {
        **selected,
        "confidence_sweep": confidence_sweep,
        "ap50": aps["0.50"],
        "map50_95": sum(valid_aps) / len(valid_aps) if valid_aps else None,
        "ap_by_iou": aps,
    }


def _person_class_id(names) -> int:
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    ids = [int(class_id) for class_id, name in entries if str(name).strip().lower() == "person"]
    if len(ids) != 1:
        raise ValueError("Model weights must contain exactly one class named 'person'")
    return ids[0]


def _source_ground_truth(dimensions: dict, sequence_annotations: dict,
                         frame: int) -> tuple[list[dict], list[tuple[float, ...]]]:
    label_width = dimensions["label_width"]
    label_height = dimensions["label_height"]
    video_width = dimensions["video_width"]
    video_height = dimensions["video_height"]
    scale_x = video_width / label_width
    scale_y = video_height / label_height
    persons = []
    ignored = []
    for x, y, width, height, mark, class_id in sequence_annotations.get(frame, []):
        x1 = max(0.0, x * scale_x)
        y1 = max(0.0, y * scale_y)
        x2 = min(float(video_width), (x + width) * scale_x)
        y2 = min(float(video_height), (y + height) * scale_y)
        if x2 <= x1 or y2 <= y1:
            continue
        box = (x1, y1, x2, y2)
        if class_id == 1 and mark > 0:
            persons.append({"box": box})
        elif class_id in DISTRACTOR_CLASSES and mark > 0:
            ignored.append(box)
    return persons, ignored


def evaluate_mot20(source_dir: str | Path, dataset_dir: str | Path,
                   weights: list[str | Path], output: str | Path,
                   split: str = "val", image_size: int = 640, device: str = "cpu",
                   confidence_threshold: float = 0.35, cpu_threads: int = 2) -> dict:
    if split not in {"val", "test"}:
        raise ValueError("MOT20 evaluation split must be val or test")
    if not weights:
        raise ValueError("Provide at least one model checkpoint")
    if type(image_size) is not int or image_size < 32 or image_size % 32:
        raise ValueError("Image size must be a positive multiple of 32")
    if not 0 < confidence_threshold < 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("CPU threads must be a positive integer")
    selected_device, model_device = resolve_device(device)
    source = Path(source_dir).expanduser().resolve()
    dataset = Path(dataset_dir).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Evaluation output already exists: {output_path}")
    dataset_report = validate_dataset(dataset / "data.yaml")
    if not dataset_report["valid"]:
        preview = "\n".join(f"- {issue}" for issue in dataset_report["issues"][:20])
        raise ValueError(f"Prepared MOT20 dataset failed validation:\n{preview}")
    provenance = json.loads((dataset / "provenance.json").read_text(encoding="utf-8"))
    source_hashes = provenance["source_sha256"]
    labels_path = source / "labels" / "MOT20Labels.zip"
    if _sha256(labels_path) != source_hashes.get("MOT20Labels.zip"):
        raise ValueError("MOT20 label archive checksum does not match the prepared dataset provenance")
    sequence_splits = provenance["sequence_splits"]
    split_sequences = set(sequence_splits[split])
    dimensions = provenance["sequence_dimensions"]
    manifest_path = dataset / "mot20_manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        manifest_rows = [
            row for row in csv.DictReader(manifest_file)
            if row["split"] == split
        ]
    if not manifest_rows:
        raise ValueError(f"Prepared MOT20 dataset has no samples for split {split}")
    if any(row["sequence"] not in split_sequences for row in manifest_rows):
        raise ValueError("MOT20 manifest contains a sequence assigned to a different split")
    for sequence in split_sequences:
        video_name = f"{sequence}-raw.mp4"
        video_path = source / "videos" / video_name
        if _sha256(video_path) != source_hashes.get(video_name):
            raise ValueError(f"MOT20 video checksum does not match provenance: {video_name}")

    from ultralytics import YOLO
    import cv2
    import psutil

    try:
        import torch

        if model_device == "cpu":
            torch.set_num_threads(cpu_threads)
    except ImportError:
        pass

    weights_results = []
    with zipfile.ZipFile(labels_path) as archive:
        ground_truth_cache = {}
        sequence_ground_truth = {
            sequence: _read_ground_truth(archive, sequence)
            for sequence in split_sequences
        }
        for weight in weights:
            checkpoint = Path(weight).expanduser().resolve()
            if not checkpoint.is_file() or checkpoint.suffix.lower() != ".pt":
                raise FileNotFoundError(f"Model checkpoint must be an existing local .pt file: {checkpoint}")
            digest = _sha256(checkpoint)
            start_load = time.perf_counter()
            model = YOLO(str(checkpoint))
            load_seconds = time.perf_counter() - start_load
            person_id = _person_class_id(model.names)
            first_image = cv2.imread(str(dataset / manifest_rows[0]["image"]))
            if first_image is None:
                raise OSError(f"Could not decode prepared image: {manifest_rows[0]['image']}")
            process = psutil.Process()
            peak_rss = process.memory_info().rss
            start_warmup = time.perf_counter()
            for _ in range(3):
                model.predict(
                    first_image, imgsz=image_size, conf=0.001, device=model_device,
                    classes=[person_id], max_det=300, verbose=False,
                )
                peak_rss = max(peak_rss, process.memory_info().rss)
            warmup_seconds = time.perf_counter() - start_warmup

            frames = []
            frame_latencies = []
            elapsed_start = time.perf_counter()
            for row in manifest_rows:
                image_path = (dataset / row["image"]).resolve()
                if not image_path.is_relative_to(dataset):
                    raise ValueError(f"MOT20 manifest image escapes dataset directory: {row['image']}")
                image = cv2.imread(str(image_path))
                if image is None:
                    raise OSError(f"Could not decode prepared image: {row['image']}")
                height, width = image.shape[:2]
                sequence = row["sequence"]
                gt_key = (sequence, int(row["frame"]))
                if gt_key not in ground_truth_cache:
                    ground_truth_cache[gt_key] = _source_ground_truth(
                        dimensions[sequence], sequence_ground_truth[sequence], gt_key[1],
                    )
                persons, ignored = ground_truth_cache[gt_key]
                before = time.perf_counter()
                results = model.predict(
                    image, imgsz=image_size, conf=0.001, device=model_device,
                    classes=[person_id], max_det=300, verbose=False,
                )
                inference_seconds = time.perf_counter() - before
                peak_rss = max(peak_rss, process.memory_info().rss)
                frame_latencies.append(inference_seconds * 1000)
                boxes = results[0].boxes
                predicted = []
                if boxes is not None and len(boxes):
                    coordinates = boxes.xyxy.cpu().tolist()
                    scores = boxes.conf.cpu().tolist()
                    for coordinates_for_box, score in zip(coordinates, scores):
                        predicted.append({
                            "box": tuple(float(value) for value in coordinates_for_box),
                            "score": float(score),
                        })
                frames.append({"persons": persons, "ignored": ignored, "predictions": predicted})

            total_elapsed = time.perf_counter() - elapsed_start
            frame_latencies.sort()
            inference_seconds_total = sum(frame_latencies) / 1000
            metrics = detection_metrics(frames, confidence_threshold)
            weights_results.append({
                "weights": str(checkpoint),
                "sha256": digest,
                "frames": len(frames),
                "model_load_seconds": load_seconds,
                "warmup_seconds_3_frames": warmup_seconds,
                "inference_seconds": inference_seconds_total,
                "end_to_end_seconds": total_elapsed,
                "inference_fps": len(frames) / inference_seconds_total if inference_seconds_total else None,
                "evaluation_fps": len(frames) / total_elapsed if total_elapsed else None,
                "frame_latency_ms": {
                    "p50": frame_latencies[int(0.50 * (len(frame_latencies) - 1))],
                    "p95": frame_latencies[int(0.95 * (len(frame_latencies) - 1))],
                    "max": frame_latencies[-1],
                },
                "peak_rss_mib": peak_rss / (1024 * 1024),
                "metrics": metrics,
            })

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset),
        "split": split,
        "sequences": sorted(split_sequences),
        "source_sha256": source_hashes,
        "frame_step": provenance["frame_step"],
        "image_size": image_size,
        "device": selected_device,
        "cpu_threads": cpu_threads if selected_device == "cpu" else None,
        "confidence_floor_for_ap": 0.001,
        "max_detections_per_frame": 300,
        "matching": (
            "Confidence-ordered greedy one-to-one IoU matching; active MOT20 class-1 "
            "pedestrians are positives. Unmatched detections overlapping marked "
            "MOT20 distractor classes 2, 6, 7, 8 or 12 at IoU >= 0.5 are ignored."
        ),
        "results": weights_results,
        "limitations": [
            "MOT20 is dense pedestrian tracking footage, not BorderShield perimeter footage.",
            "Box-height bins represent apparent pixel scale, not calibrated physical distance.",
            "This is a detection evaluation, not identity tracking or zone-entry alert evaluation.",
            "MOT20-style distractor filtering is applied; metrics are not official TrackEval scores.",
            "The detector's 300-detection cap matches the runtime default and may cap recall in dense frames.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False))
    return report
