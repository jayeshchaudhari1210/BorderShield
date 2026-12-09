"""Locally persisted dashboard preferences."""
import json
import os
import tempfile
from pathlib import Path

from .records import DEFAULT_CLASS_NAMES, Settings

SETTINGS_FILENAME = "app-settings.json"
SETTINGS_VERSION = 1


def default_settings() -> dict:
    return {
        "schema_version": SETTINGS_VERSION,
        "data_dir": "data",
        "model_weights": "",
        "class_names": list(DEFAULT_CLASS_NAMES),
        "device": "auto",
        "confidence": 0.35,
        "image_size": 320,
        "cpu_threads": 2,
        "save_video": True,
        "boundary_margin": 0.005,
        "track_expiry": 1.0,
        "recovery_seconds": 3.0,
        "medium_dwell_seconds": 5.0,
        "high_dwell_seconds": 15.0,
        "repeat_entry_count": 3,
        "repeat_window_seconds": 60.0,
    }


def settings_path(data_dir: str | Path) -> Path:
    return Path(data_dir).expanduser().resolve() / SETTINGS_FILENAME


def validate_settings(values: dict) -> dict:
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    merged = default_settings()
    merged.update(values)
    if merged.get("schema_version") != SETTINGS_VERSION:
        raise ValueError("Unsupported dashboard settings version")
    if not isinstance(merged.get("model_weights"), str):
        raise ValueError("Model weights setting must be a path string")
    if not isinstance(merged.get("data_dir"), str) or not merged["data_dir"].strip():
        raise ValueError("Data folder setting must be a nonempty path string")
    if (not isinstance(merged.get("class_names"), list) or not merged["class_names"]
            or any(name not in DEFAULT_CLASS_NAMES for name in merged["class_names"])
            or len(set(merged["class_names"])) != len(merged["class_names"])):
        raise ValueError("Invalid dashboard settings: choose one or more unique BorderShield object classes")
    try:
        Settings(
            source=0,
            weights=merged["model_weights"] or "unselected.pt",
            confidence=merged["confidence"],
            image_size=merged["image_size"],
            device=merged["device"],
            cpu_threads=merged["cpu_threads"],
            class_names=tuple(merged["class_names"]),
            save_video=merged["save_video"],
            boundary_margin=merged["boundary_margin"],
            track_expiry=merged["track_expiry"],
            recovery_seconds=merged["recovery_seconds"],
            medium_dwell_seconds=merged["medium_dwell_seconds"],
            high_dwell_seconds=merged["high_dwell_seconds"],
            repeat_entry_count=merged["repeat_entry_count"],
            repeat_window_seconds=merged["repeat_window_seconds"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid dashboard settings: {exc}") from exc
    if type(merged["save_video"]) is not bool:
        raise ValueError("Annotated video setting must be true or false")
    return merged


def load_settings(data_dir: str | Path) -> tuple[dict, str | None]:
    path = settings_path(data_dir)
    if not path.exists():
        return default_settings(), None
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
        return validate_settings(values), None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return default_settings(), f"Could not load saved settings: {exc}. Defaults are in use."


def save_settings(data_dir: str | Path, values: dict) -> Path:
    validated = validate_settings(values)
    path = settings_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".app-settings-", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(validated, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return path
