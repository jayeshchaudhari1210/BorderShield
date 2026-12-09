import hashlib
import json
import math
from pathlib import Path

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
TARGET_CLASSES = ("person", "car", "motorcycle", "bus", "truck", "dog")


def _read_dataset_config(path: Path) -> tuple[Path, dict, list[str]]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Dataset validation requires PyYAML from the project dependencies") from exc
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read dataset config: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("Dataset config must be a YAML object")

    root_value = config.get("path", ".")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("Dataset config 'path' must be a nonempty directory path")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()
    names = config.get("names")
    if isinstance(names, dict):
        try:
            ordered_names = [names.get(index, names.get(str(index)))
                             for index in range(len(names))]
        except (TypeError, ValueError):
            ordered_names = []
    elif isinstance(names, list):
        ordered_names = names
    else:
        ordered_names = []
    if (not ordered_names or len(ordered_names) > len(TARGET_CLASSES)
            or tuple(ordered_names) != TARGET_CLASSES[:len(ordered_names)]):
        raise ValueError("Dataset classes must be a contiguous prefix of: " + ", ".join(TARGET_CLASSES))
    return root, config, ordered_names


def validate_dataset(config_path: str | Path) -> dict:
    config_file = Path(config_path).expanduser().resolve()
    root, config, ordered_names = _read_dataset_config(config_file)
    issues: list[str] = []
    split_data: dict[str, dict] = {}
    hashes: dict[str, str] = {}

    for split in SPLITS:
        split_value = config.get(split)
        if not isinstance(split_value, str) or not split_value.strip():
            issues.append(f"{split}: config must point to an image directory")
            continue
        image_dir = (root / split_value).resolve()
        if not image_dir.is_relative_to(root):
            issues.append(f"{split}: image directory escapes the configured dataset root")
            continue
        if not image_dir.is_dir():
            issues.append(f"{split}: image directory does not exist: {image_dir}")
            continue
        try:
            relative_images = sorted(
                image.relative_to(image_dir)
                for image in image_dir.rglob("*")
                if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES
            )
        except OSError as exc:
            issues.append(f"{split}: could not list images: {exc}")
            continue
        if not relative_images:
            issues.append(f"{split}: no supported images found")
        label_dir = root / "labels" / split
        if not label_dir.resolve().is_relative_to(root):
            issues.append(f"{split}: label directory escapes the configured dataset root")
            continue
        counts = {"images": len(relative_images), "labels": 0, "empty_labels": 0, "boxes": 0}
        image_names = {relative.as_posix() for relative in relative_images}
        seen_label_paths: set[str] = set()
        for relative in relative_images:
            image_path = image_dir / relative
            if not image_path.resolve().is_relative_to(root):
                issues.append(f"{split}: image path escapes the configured dataset root: {relative}")
                continue
            label_path = label_dir / relative.with_suffix(".txt")
            label_key = relative.with_suffix("").as_posix()
            if label_key in seen_label_paths:
                issues.append(f"{split}: multiple image files share one label path: {label_key}")
                continue
            seen_label_paths.add(label_key)
            try:
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                previous_split = hashes.get(digest)
                if previous_split is not None and previous_split != split:
                    issues.append(f"{split}: exact duplicate image also appears in {previous_split}: {relative}")
                hashes[digest] = split
            except OSError as exc:
                issues.append(f"{split}: could not read image {relative}: {exc}")
                continue
            if not label_path.is_file():
                issues.append(f"{split}: missing label file for {relative}")
                continue
            try:
                import cv2

                image = cv2.imread(str(image_path))
                if image is None:
                    issues.append(f"{split}: image cannot be decoded: {relative}")
                    continue
                height, width = image.shape[:2]
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                issues.append(f"{split}: could not read {relative} or its labels: {exc}")
                continue
            counts["labels"] += 1
            nonempty = [line for line in lines if line.strip()]
            if not nonempty:
                counts["empty_labels"] += 1
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                fields = line.split()
                context = f"{relative}.txt:{line_number}"
                if len(fields) != 5:
                    issues.append(f"{split}: {context} must contain class and four box values")
                    continue
                try:
                    class_value = float(fields[0])
                    box = [float(value) for value in fields[1:]]
                except ValueError:
                    issues.append(f"{split}: {context} contains a non-numeric value")
                    continue
                if (not math.isfinite(class_value) or class_value != int(class_value)
                        or not 0 <= class_value < len(config["names"])):
                    issues.append(f"{split}: {context} class ID must be an integer from 0 to {len(config['names']) - 1}")
                    continue
                if not all(math.isfinite(value) for value in box):
                    issues.append(f"{split}: {context} contains a non-finite box value")
                    continue
                center_x, center_y, box_width, box_height = box
                if (box_width <= 0 or box_height <= 0 or center_x < 0 or center_x > 1
                        or center_y < 0 or center_y > 1
                        or center_x - box_width / 2 < 0 or center_x + box_width / 2 > 1
                        or center_y - box_height / 2 < 0 or center_y + box_height / 2 > 1):
                    issues.append(f"{split}: {context} box must have positive size and fit within [0, 1]")
                    continue
                if width <= 0 or height <= 0:
                    issues.append(f"{split}: image has invalid dimensions: {relative}")
                    continue
                counts["boxes"] += 1
        label_files = set()
        if label_dir.is_dir():
            label_files = {file.relative_to(label_dir).with_suffix("").as_posix()
                           for file in label_dir.rglob("*.txt") if file.is_file()}
        expected_stems = {Path(name).with_suffix("").as_posix() for name in image_names}
        for orphan in sorted(label_files - expected_stems):
            issues.append(f"{split}: label file has no matching image: {orphan}.txt")
        split_data[split] = counts

    return {
        "config": str(config_file),
        "dataset_root": str(root),
        "class_names": ordered_names,
        "valid": not issues,
        "splits": split_data,
        "issues": issues,
        "limitations": [
            "Exact file hashes detect duplicate images, not near-duplicate or adjacent video frames.",
            "Passing structural checks does not prove annotation quality or representative coverage.",
        ],
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2)
