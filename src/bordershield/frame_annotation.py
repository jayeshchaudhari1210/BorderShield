import csv
from pathlib import Path

from .dataset_validation import TARGET_CLASSES

MANIFEST_FIELDS = (
    "image", "frame_index", "source_time_seconds", "image_sha256", "annotation_status",
)


def _read_manifest(path: Path) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not set(MANIFEST_FIELDS).issubset(reader.fieldnames or ()):
                raise ValueError("Frame manifest is missing required columns")
            return list(reader)
    except OSError as exc:
        raise ValueError(f"Could not read frame manifest: {exc}") from exc


def _save_manifest(path: Path, rows: list[dict]):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def annotate_frames(input_dir: str | Path) -> dict:
    import cv2

    root = Path(input_dir).expanduser().resolve()
    manifest_path = root / "manifest.csv"
    rows = _read_manifest(manifest_path)
    if not rows:
        raise ValueError("Frame manifest contains no images")
    labels_root = root / "labels"
    labels_root.mkdir(exist_ok=True)
    window = "BorderShield object annotation"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    reviewed = 0
    try:
        for row in rows:
            if row["annotation_status"] != "pending":
                continue
            image_relative = Path(row["image"])
            image_path = (root / image_relative).resolve()
            if not image_path.is_relative_to(root) or not image_path.is_file():
                raise ValueError(f"Manifest image is missing or escapes input directory: {row['image']}")
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not decode image: {row['image']}")
            height, width = image.shape[:2]
            boxes = []
            active_class = 0
            while True:
                canvas = image.copy()
                for index, (class_id, x, y, box_width, box_height) in enumerate(boxes, start=1):
                    cv2.rectangle(canvas, (x, y), (x + box_width, y + box_height), (0, 220, 80), 2)
                    cv2.putText(canvas, f"{TARGET_CLASSES[class_id]} {index}", (x, max(16, y - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 80), 1, cv2.LINE_AA)
                classes = "  ".join(f"{i + 1}:{name}" for i, name in enumerate(TARGET_CLASSES))
                instructions = f"Class {active_class + 1}: {TARGET_CLASSES[active_class]} | {classes}"
                instructions += " | A add box  U undo  C clear  S save  E empty  N skip  Q quit"
                cv2.putText(canvas, instructions, (8, max(18, height - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, min(.5, max(.3, width / 1000)),
                            (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(window, canvas)
                key = cv2.waitKey(0) & 0xFF
                if ord("1") <= key <= ord(str(len(TARGET_CLASSES))):
                    active_class = key - ord("1")
                elif key == ord("a"):
                    x, y, box_width, box_height = cv2.selectROI(
                        window, canvas, fromCenter=False, showCrosshair=True)
                    if box_width > 0 and box_height > 0:
                        boxes.append((active_class, int(x), int(y), int(box_width), int(box_height)))
                elif key == ord("u"):
                    if boxes:
                        boxes.pop()
                elif key == ord("c"):
                    boxes.clear()
                elif key == ord("n"):
                    break
                elif key == ord("q"):
                    pending = sum(item["annotation_status"] == "pending" for item in rows)
                    return {"reviewed": reviewed, "pending": pending, "quit": True}
                elif key == ord("s") and boxes:
                    status = "annotated"
                    break
                elif key == ord("e") and not boxes:
                    status = "reviewed_empty"
                    break
            if key == ord("n"):
                continue
            label_image = Path(*image_relative.parts[1:]) if image_relative.parts[0] == "images" else image_relative
            label_relative = Path("labels") / label_image.with_suffix(".txt")
            label_path = (root / label_relative).resolve()
            if not label_path.is_relative_to(root):
                raise ValueError(f"Label path escapes input directory: {label_relative}")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"{class_id} {(x + box_width / 2) / width:.6f} {(y + box_height / 2) / height:.6f} "
                f"{box_width / width:.6f} {box_height / height:.6f}"
                for class_id, x, y, box_width, box_height in boxes
            ]
            temporary = label_path.with_suffix(".txt.tmp")
            temporary.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            temporary.replace(label_path)
            row["annotation_status"] = status
            _save_manifest(manifest_path, rows)
            reviewed += 1
    finally:
        cv2.destroyWindow(window)

    return {
        "reviewed": reviewed,
        "pending": sum(row["annotation_status"] == "pending" for row in rows),
        "quit": False,
        "labels_dir": str(labels_root),
    }
