import configparser
import csv
import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import yaml

from .dataset_validation import validate_dataset

MOT20_TRAIN_SEQUENCES = ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05")
DEFAULT_SPLITS = {
    "train": ("MOT20-02", "MOT20-05"),
    "val": ("MOT20-01",),
    "test": ("MOT20-03",),
}
LABELS_MEMBER = "MOT20Labels/train/{sequence}/gt/gt.txt"
SEQINFO_MEMBER = "MOT20Labels/train/{sequence}/seqinfo.ini"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_ground_truth(archive: zipfile.ZipFile, sequence: str) -> dict[int, list[tuple]]:
    member = LABELS_MEMBER.format(sequence=sequence)
    try:
        text = archive.read(member).decode("utf-8")
    except KeyError as exc:
        raise ValueError(f"MOT20 labels are missing {member}") from exc
    annotations: dict[int, list[tuple]] = {}
    for line_number, row in enumerate(csv.reader(text.splitlines()), start=1):
        if len(row) != 9:
            raise ValueError(f"{member}:{line_number} must contain exactly 9 fields")
        try:
            frame = int(row[0])
            x, y, width, height = (float(value) for value in row[2:6])
            mark = float(row[6])
            class_id = int(row[7])
        except ValueError as exc:
            raise ValueError(f"{member}:{line_number} contains invalid values") from exc
        if frame < 1 or width <= 0 or height <= 0:
            raise ValueError(f"{member}:{line_number} has an invalid frame or box")
        if not all(math.isfinite(value) for value in (x, y, width, height, mark)):
            raise ValueError(f"{member}:{line_number} contains non-finite values")
        annotations.setdefault(frame, []).append((x, y, width, height, mark, class_id))
    return annotations


def _seqinfo(archive: zipfile.ZipFile, sequence: str) -> tuple[int, int, int]:
    member = SEQINFO_MEMBER.format(sequence=sequence)
    try:
        content = archive.read(member).decode("utf-8")
    except KeyError as exc:
        raise ValueError(f"MOT20 labels are missing {member}") from exc
    config = configparser.ConfigParser()
    config.read_string(content)
    try:
        section = config["Sequence"]
        return section.getint("seqLength"), section.getint("imWidth"), section.getint("imHeight")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{member} has invalid sequence metadata") from exc


def _yolo_box(annotation: tuple, width: int, height: int,
              scale_x: float, scale_y: float) -> str | None:
    x, y, box_width, box_height, mark, class_id = annotation
    if mark <= 0 or class_id != 1:
        return None
    x, box_width = x * scale_x, box_width * scale_x
    y, box_height = y * scale_y, box_height * scale_y
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + box_width), min(float(height), y + box_height)
    if x2 <= x1 or y2 <= y1:
        return None
    epsilon = 1e-6
    if x1 == 0:
        x1 = epsilon * width
    if y1 == 0:
        y1 = epsilon * height
    if x2 == width:
        x2 -= epsilon * width
    if y2 == height:
        y2 -= epsilon * height
    center_x = (x1 + x2) / 2 / width
    center_y = (y1 + y2) / 2 / height
    normalized_width = (x2 - x1) / width
    normalized_height = (y2 - y1) / height
    return f"0 {center_x:.8f} {center_y:.8f} {normalized_width:.8f} {normalized_height:.8f}"


def prepare_mot20_dataset(source_dir: str | Path, output_dir: str | Path, frame_step: int = 5,
                          train_sequences: tuple[str, ...] = DEFAULT_SPLITS["train"],
                          val_sequences: tuple[str, ...] = DEFAULT_SPLITS["val"],
                          test_sequences: tuple[str, ...] = DEFAULT_SPLITS["test"]) -> dict:
    if type(frame_step) is not int or frame_step < 1:
        raise ValueError("Frame step must be a positive integer")
    assignments = {
        "train": tuple(train_sequences),
        "val": tuple(val_sequences),
        "test": tuple(test_sequences),
    }
    if any(not assignments[split] for split in assignments):
        raise ValueError("Provide at least one MOT20 sequence for each split")
    all_sequences = [sequence for split in assignments.values() for sequence in split]
    if (len(set(all_sequences)) != len(all_sequences)
            or any(sequence not in MOT20_TRAIN_SEQUENCES for sequence in all_sequences)):
        raise ValueError("Use distinct official MOT20 training sequences across the splits")

    source = Path(source_dir).expanduser().resolve()
    labels_path = source / "labels" / "MOT20Labels.zip"
    videos = {sequence: source / "videos" / f"{sequence}-raw.mp4" for sequence in all_sequences}
    if not labels_path.is_file():
        raise FileNotFoundError(f"MOT20 label archive not found: {labels_path}")
    missing_videos = [str(path) for path in videos.values() if not path.is_file()]
    if missing_videos:
        raise FileNotFoundError("MOT20 source videos are missing: " + ", ".join(missing_videos))
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        import cv2

        with zipfile.ZipFile(labels_path) as archive:
            split_counts = {}
            sequence_dimensions = {}
            source_checksums = {"MOT20Labels.zip": _sha256(labels_path)}
            for sequence, video_path in videos.items():
                source_checksums[video_path.name] = _sha256(video_path)
            manifest_path = staging / "mot20_manifest.csv"
            with manifest_path.open("x", encoding="utf-8", newline="") as manifest_file:
                writer = csv.DictWriter(manifest_file, fieldnames=(
                    "split", "sequence", "frame", "image", "positive_boxes",
                ))
                writer.writeheader()
                for split, sequences in assignments.items():
                    split_counts[split] = {"sequences": list(sequences), "images": 0, "person_boxes": 0}
                    for sequence in sequences:
                        expected_frames, expected_width, expected_height = _seqinfo(archive, sequence)
                        ground_truth = _read_ground_truth(archive, sequence)
                        capture = cv2.VideoCapture(str(videos[sequence]))
                        if not capture.isOpened():
                            capture.release()
                            raise OSError(f"Could not open MOT20 video: {videos[sequence]}")
                        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                        if frame_count != expected_frames or width <= 0 or height <= 0:
                            capture.release()
                            raise ValueError(
                                f"{sequence} video metadata {frame_count}x{width}x{height} "
                                f"does not match label frame count {expected_frames}"
                            )
                        scale_x, scale_y = width / expected_width, height / expected_height
                        if abs(scale_x - scale_y) > max(scale_x, scale_y) * 0.01:
                            capture.release()
                            raise ValueError(f"{sequence} video and labels have different aspect ratios")
                        sequence_dimensions[sequence] = {
                            "label_width": expected_width,
                            "label_height": expected_height,
                            "video_width": width,
                            "video_height": height,
                            "label_to_video_scale": [scale_x, scale_y],
                        }
                        image_dir = staging / "images" / split / sequence
                        label_dir = staging / "labels" / split / sequence
                        image_dir.mkdir(parents=True)
                        label_dir.mkdir(parents=True)
                        frame_number = 0
                        try:
                            while True:
                                success, image = capture.read()
                                if not success:
                                    break
                                frame_number += 1
                                if (frame_number - 1) % frame_step:
                                    continue
                                filename = f"frame_{frame_number:06d}.jpg"
                                image_path = image_dir / filename
                                if not cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                                    raise OSError(f"Could not write extracted MOT20 frame: {image_path}")
                                label_path = label_dir / f"{Path(filename).stem}.txt"
                                person_labels = [
                                    label for annotation in ground_truth.get(frame_number, [])
                                    if (label := _yolo_box(
                                        annotation, width, height, scale_x, scale_y,
                                    )) is not None
                                ]
                                label_path.write_text(
                                    "\n".join(person_labels) + ("\n" if person_labels else ""),
                                    encoding="utf-8",
                                )
                                relative_image = image_path.relative_to(staging).as_posix()
                                writer.writerow({
                                    "split": split,
                                    "sequence": sequence,
                                    "frame": frame_number,
                                    "image": relative_image,
                                    "positive_boxes": len(person_labels),
                                })
                                split_counts[split]["images"] += 1
                                split_counts[split]["person_boxes"] += len(person_labels)
                        finally:
                            capture.release()
                        if frame_number != expected_frames:
                            raise ValueError(
                                f"{sequence} decoded {frame_number} frames; expected {expected_frames}"
                            )

        data_yaml = staging / "data.yaml"
        config = {
            "path": str(staging),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "person"},
        }
        data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        validation = validate_dataset(data_yaml)
        if not validation["valid"]:
            preview = "\n".join(f"- {issue}" for issue in validation["issues"][:20])
            raise ValueError(f"Prepared MOT20 dataset failed validation:\n{preview}")
        provenance = {
            "source": "MOTChallenge MOT20 training sequences",
            "source_url": "https://motchallenge.net/data/MOT20/",
            "license": "CC BY-NC-SA 3.0; third-party source conditions may also apply",
            "local_use": "Non-commercial research/education only; do not redistribute source images",
            "frame_step": frame_step,
            "sequence_splits": {split: list(sequences) for split, sequences in assignments.items()},
            "source_sha256": source_checksums,
            "split_counts": split_counts,
            "sequence_dimensions": sequence_dimensions,
            "annotation_policy": (
                "Only MOT class 1 pedestrian rows with nonzero mark are exported as person boxes. "
                "Other classes and zero-marked rows are not training positives."
            ),
        }
        (staging / "provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8",
        )
        config["path"] = str(output)
        data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        staging.rename(output)
        return {
            "dataset_dir": str(output),
            "data_yaml": str(output / "data.yaml"),
            "frame_step": frame_step,
            "splits": split_counts,
            "validation": validation["splits"],
        }
    finally:
        if staging.exists():
            shutil.rmtree(staging)
