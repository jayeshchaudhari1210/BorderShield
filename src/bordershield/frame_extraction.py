import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

from .vision import VideoInput


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def extract_frames(video_path: str | Path, output_dir: str | Path,
                   interval_seconds: float = 1.0, max_frames: int | None = None) -> dict:
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Frame extraction interval must be finite and positive")
    if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
        raise ValueError("Maximum extracted frames must be a positive integer")
    source_path = Path(video_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Video not found: {source_path}")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Extraction output already exists: {output}")

    source_digest = _sha256(source_path)
    source = VideoInput(str(source_path))
    rows = []
    next_sample = 0.0
    created = False
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        images_dir = output / "images"
        images_dir.mkdir()
        import cv2

        while max_frames is None or len(rows) < max_frames:
            frame = source.read()
            if frame is None:
                break
            if frame.source_time + 1e-9 < next_sample:
                continue
            filename = f"frame-{frame.index:08d}-{round(frame.source_time * 1000):012d}ms.jpg"
            destination = images_dir / filename
            if not cv2.imwrite(str(destination), frame.image):
                raise OSError(f"Could not save extracted frame: {filename}")
            rows.append({
                "image": f"images/{filename}",
                "frame_index": frame.index,
                "source_time_seconds": f"{frame.source_time:.6f}",
                "image_sha256": _sha256(destination),
                "annotation_status": "pending",
            })
            while next_sample <= frame.source_time + 1e-9:
                next_sample += interval_seconds
        if not rows:
            raise ValueError("Video contains no frames to extract")
        manifest_path = output / "manifest.csv"
        with manifest_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        session = {
            "session_id": output.name,
            "source_filename": source_path.name,
            "source_sha256": source_digest,
            "interval_seconds": interval_seconds,
            "frames_extracted": len(rows),
            "annotation_status": "pending",
        }
        with (output / "session.json").open("x", encoding="utf-8") as handle:
            json.dump(session, handle, indent=2)
        return {
            "output_dir": str(output),
            "source_filename": source_path.name,
            "source_sha256": source_digest,
            "frames_extracted": len(rows),
            "interval_seconds": interval_seconds,
            "manifest": str(manifest_path),
            "annotation_status": "pending",
            "warning": "Extracted frames have not been annotated and are not ready for training.",
        }
    except Exception:
        if created:
            shutil.rmtree(output)
        raise
    finally:
        source.close()
