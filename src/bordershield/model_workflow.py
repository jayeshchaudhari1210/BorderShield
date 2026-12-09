import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from .dataset_validation import validate_dataset

RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validated_dataset(data: str | Path):
    report = validate_dataset(data)
    if not report["valid"]:
        preview = "\n".join(f"- {issue}" for issue in report["issues"][:20])
        more = f"\n- and {len(report['issues']) - 20} more issue(s)" if len(report["issues"]) > 20 else ""
        raise ValueError(f"Dataset validation failed:\n{preview}{more}")
    return report


def _metrics_dict(metrics) -> dict:
    results = getattr(metrics, "results_dict", None)
    if not isinstance(results, dict):
        raise ValueError("Ultralytics did not return a results_dict for evaluation")
    normalized = {}
    for key, value in results.items():
        number = float(value)
        normalized[str(key)] = number if math.isfinite(number) else None
    return normalized


def _checkpoint(path: str | Path) -> tuple[Path, str]:
    weight_path = Path(path).expanduser().resolve()
    if not weight_path.is_file() or weight_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"Model checkpoint must be an existing local .pt file: {weight_path}")
    with weight_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return weight_path, digest


def evaluate_models(data: str | Path, weights: list[str | Path], output: str | Path,
                    image_size: int = 640, device: str = "cpu", split: str = "test") -> dict:
    if not weights:
        raise ValueError("Provide at least one model checkpoint")
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    if type(image_size) is not int or image_size < 32 or image_size % 32:
        raise ValueError("Image size must be a positive multiple of 32")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Device must be a nonempty device string")
    dataset_report = _validated_dataset(data)
    checkpoints = [_checkpoint(path) for path in weights]
    output_path = Path(output).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Evaluation output already exists: {output_path}")
    from ultralytics import YOLO

    results = []
    for checkpoint, digest in checkpoints:
        model = YOLO(str(checkpoint))
        metrics = model.val(data=str(Path(data).expanduser().resolve()),
                            split=split, imgsz=image_size, device=device, verbose=False)
        results.append({
            "weights": str(checkpoint),
            "sha256": digest,
            "metrics": _metrics_dict(metrics),
        })
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_report,
        "split": split,
        "image_size": image_size,
        "device": device,
        "results": results,
        "limitations": [
            "Detector metrics do not measure zone-entry alert quality.",
            "This report does not select a winning model; inspect errors and measure events separately.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False))
    return report


def train_model(data: str | Path, weights: str | Path, output_dir: str | Path,
                epochs: int = 20, image_size: int = 320, batch: int = 2,
                device: str = "cpu") -> dict:
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive integer")
    if type(batch) is not int or batch < 1:
        raise ValueError("Batch size must be a positive integer")
    if type(image_size) is not int or image_size < 32 or image_size % 32:
        raise ValueError("Image size must be a positive multiple of 32")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Device must be a nonempty device string")
    dataset_report = _validated_dataset(data)
    checkpoint, digest = _checkpoint(weights)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    name = output.name
    if not RUN_NAME.fullmatch(name):
        raise ValueError("Training output directory name must use letters, numbers, '-' or '_'")
    output.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    training = model.train(
        data=str(Path(data).expanduser().resolve()),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=device,
        workers=0,
        seed=42,
        project=str(output.parent),
        name=name,
        exist_ok=False,
    )
    best = output / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished but best checkpoint was not created: {best}")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_report,
        "base_weights": str(checkpoint),
        "base_weights_sha256": digest,
        "output_dir": str(output),
        "best_weights": str(best),
        "epochs": epochs,
        "image_size": image_size,
        "batch": batch,
        "device": device,
        "results": _metrics_dict(training) if getattr(training, "results_dict", None) is not None else None,
        "warning": "Evaluate this checkpoint once on the frozen test split before claiming improvement.",
    }
    with (output / "training-summary.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False))
    return report
