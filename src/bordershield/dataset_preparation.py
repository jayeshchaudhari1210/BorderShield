import json
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from .dataset_validation import TARGET_CLASSES, validate_dataset
from .frame_annotation import _read_manifest

SPLITS = ("train", "val", "test")
SESSION_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _session_files(session_dir: Path) -> list[tuple[Path, Path]]:
    manifest_path = session_dir / "manifest.csv"
    rows = _read_manifest(manifest_path)
    if not rows:
        raise ValueError(f"{session_dir} has no manifest rows")
    files = []
    for row in rows:
        if row["annotation_status"] not in {"annotated", "reviewed_empty"}:
            raise ValueError(f"{session_dir}: {row['image']} is still pending annotation")
        image_relative = Path(row["image"])
        image_path = (session_dir / image_relative).resolve()
        if not image_path.is_relative_to(session_dir) or not image_path.is_file():
            raise ValueError(f"{session_dir}: image is missing or escapes the session directory: {row['image']}")
        if image_relative.parts and image_relative.parts[0] == "images":
            label_relative = Path("labels", *image_relative.parts[1:]).with_suffix(".txt")
        else:
            label_relative = Path("labels") / image_relative.with_suffix(".txt")
        label_path = (session_dir / label_relative).resolve()
        if not label_path.is_relative_to(session_dir) or not label_path.is_file():
            raise ValueError(f"{session_dir}: label file is missing for {row['image']}")
        files.append((image_path, label_path))
    return files


def prepare_dataset(train: list[str | Path], val: list[str | Path], test: list[str | Path],
                    output_dir: str | Path) -> dict:
    assignments = {"train": train, "val": val, "test": test}
    if any(not assignments[split] for split in SPLITS):
        raise ValueError("Provide at least one complete recording session for every split")

    all_sessions: set[Path] = set()
    prepared: dict[str, list[tuple[str, Path, list[tuple[Path, Path]]]]] = {}
    for split, raw_sessions in assignments.items():
        prepared[split] = []
        names: set[str] = set()
        for raw_session in raw_sessions:
            session = Path(raw_session).expanduser().resolve()
            if session in all_sessions:
                raise ValueError("Each recording session must belong to exactly one split")
            all_sessions.add(session)
            name = session.name
            if not SESSION_NAME.fullmatch(name) or name in names:
                raise ValueError(f"Session folder names must be unique simple names: {name!r}")
            names.add(name)
            files = _session_files(session)
            prepared[split].append((name, session, files))

    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        counts = {}
        for split in SPLITS:
            counts[split] = {"sessions": len(assignments[split]), "images": 0, "boxes": 0,
                             "class_boxes": {name: 0 for name in TARGET_CLASSES},
                             "reviewed_empty": 0}
            image_root = staging / "images" / split
            label_root = staging / "labels" / split
            provenance_root = staging / "provenance" / split
            image_root.mkdir(parents=True)
            label_root.mkdir(parents=True)
            provenance_root.mkdir(parents=True)
            seen_images = set()
            for session_name, session_dir, files in prepared[split]:
                provenance_dir = provenance_root / session_name
                provenance_dir.mkdir()
                manifest = session_dir / "manifest.csv"
                shutil.copy2(manifest, provenance_dir / "manifest.csv")
                session_metadata = session_dir / "session.json"
                if session_metadata.is_file():
                    shutil.copy2(session_metadata, provenance_dir / "session.json")
                else:
                    with (provenance_dir / "session.json").open("x", encoding="utf-8") as handle:
                        json.dump({"session_id": session_name, "metadata_status": "not-recorded"},
                                  handle, indent=2)
                for source_image, source_label in files:
                    image_relative = Path(session_name) / source_image.name
                    label_relative = image_relative.with_suffix(".txt")
                    if image_relative in seen_images:
                        raise ValueError(f"Session contains duplicate image filename: {image_relative}")
                    seen_images.add(image_relative)
                    destination_image = image_root / image_relative
                    destination_label = label_root / label_relative
                    destination_image.parent.mkdir(parents=True, exist_ok=True)
                    destination_label.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_image, destination_image)
                    shutil.copy2(source_label, destination_label)
                    label_lines = [line for line in source_label.read_text(encoding="utf-8").splitlines()
                                   if line.strip()]
                    counts[split]["images"] += 1
                    counts[split]["boxes"] += len(label_lines)
                    for line in label_lines:
                        class_id = int(line.split()[0])
                        if not 0 <= class_id < len(TARGET_CLASSES):
                            raise ValueError(f"Invalid target class ID {class_id} in {source_label}")
                        counts[split]["class_boxes"][TARGET_CLASSES[class_id]] += 1
                    counts[split]["reviewed_empty"] += not label_lines

        config = {
            "path": str(staging),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {index: name for index, name in enumerate(TARGET_CLASSES)},
        }
        data_yaml = staging / "data.yaml"
        with data_yaml.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        validation = validate_dataset(data_yaml)
        if not validation["valid"]:
            issues = "\n".join(f"- {issue}" for issue in validation["issues"][:20])
            raise ValueError(f"Prepared dataset failed validation:\n{issues}")
        config["path"] = str(output)
        with data_yaml.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"dataset_dir": str(output), "data_yaml": str(output / "data.yaml"), "splits": counts}
