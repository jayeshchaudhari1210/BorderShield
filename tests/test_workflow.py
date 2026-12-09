import csv
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from bordershield.cli import main, parser
from bordershield.dataset_preparation import prepare_dataset
from bordershield.dataset_validation import TARGET_CLASSES, validate_dataset
from bordershield.event_evaluation import evaluate_events
from bordershield.frame_extraction import extract_frames
from bordershield.vision import resolve_device


def _session(root, name, pixel):
    session = root / name
    image = session / "images" / "frame.jpg"
    label = session / "labels" / "frame.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.full((24, 32, 3), pixel, np.uint8))
    label.write_text("", encoding="utf-8")
    with (session / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "image", "frame_index", "source_time_seconds", "image_sha256", "annotation_status",
        ))
        writer.writeheader()
        writer.writerow({
            "image": "images/frame.jpg",
            "frame_index": 0,
            "source_time_seconds": "0",
            "image_sha256": "test",
            "annotation_status": "reviewed_empty",
        })
    return session


def test_prepare_dataset_preserves_session_splits_and_validates(tmp_path):
    train = _session(tmp_path, "train-session", 10)
    val = _session(tmp_path, "val-session", 90)
    test = _session(tmp_path, "test-session", 180)

    report = prepare_dataset([train], [val], [test], tmp_path / "output" / "dataset")

    assert report["splits"]["train"]["reviewed_empty"] == 1
    validation = validate_dataset(report["data_yaml"])
    assert validation["valid"]
    assert validation["splits"]["val"]["images"] == 1
    config = yaml.safe_load((tmp_path / "output" / "dataset" / "data.yaml").read_text())
    assert config["names"] == dict(enumerate(TARGET_CLASSES))


def test_dataset_validator_rejects_class_outside_target_set(tmp_path):
    root = tmp_path / "dataset"
    for split, pixel in zip(("train", "val", "test"), (10, 90, 180)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "frame.jpg"), np.full((24, 32, 3), pixel, np.uint8))
        (label_dir / "frame.txt").write_text("6 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({
        "path": str(root), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": dict(enumerate(TARGET_CLASSES)),
    }), encoding="utf-8")

    report = validate_dataset(data)
    assert not report["valid"]
    assert any("class ID must be an integer" in issue for issue in report["issues"])


def test_dataset_validator_accepts_target_class_ids(tmp_path):
    root = tmp_path / "dataset"
    for split, pixel in zip(("train", "val", "test"), (10, 90, 180)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "frame.jpg"), np.full((24, 32, 3), pixel, np.uint8))
        (label_dir / "frame.txt").write_text("5 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({
        "path": str(root), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": dict(enumerate(TARGET_CLASSES)),
    }), encoding="utf-8")

    report = validate_dataset(data)

    assert report["valid"]
    assert report["class_names"] == list(TARGET_CLASSES)
    assert report["splits"]["test"]["boxes"] == 1


def test_frame_extraction_creates_missing_parent(clip, tmp_path):
    output = tmp_path / "generated" / "session"
    result = extract_frames(clip, output, interval_seconds=0.1, max_frames=2)
    assert result["frames_extracted"] == 2
    assert (output / "manifest.csv").is_file()
    assert (output / "session.json").is_file()


def test_failed_frame_extraction_removes_partial_output(clip, tmp_path, monkeypatch):
    output = tmp_path / "generated" / "incomplete"
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    with pytest.raises(OSError, match="Could not save extracted frame"):
        extract_frames(clip, output, interval_seconds=0.1, max_frames=1)
    assert not output.exists()


def test_event_scoring_ignores_dwell_alerts(tmp_path):
    truth = tmp_path / "truth.csv"
    truth.write_text("zone_id,entry_time_seconds\ngate,0.5\n", encoding="utf-8")
    events = tmp_path / "events.json"
    events.write_text(json.dumps({"events": [
        {"zone_id": "gate", "source_time": 0.5, "event_type": "zone_entry"},
        {"zone_id": "gate", "source_time": 0.6, "event_type": "loitering"},
        {"zone_id": "gate", "source_time": 0.7, "event_type": "sustained_intrusion"},
    ]}), encoding="utf-8")

    report = evaluate_events(truth, events, duration_seconds=10)
    assert report["alerts"] == 1
    assert report["summary"]["true_positives"] == 1
    assert report["summary"]["false_positives"] == 0


def test_event_scoring_counts_one_multi_zone_event_for_each_zone(tmp_path):
    truth = tmp_path / "multi-truth.csv"
    truth.write_text("zone_id,entry_time_seconds\ngate,0.5\nyard,0.5\n", encoding="utf-8")
    events = tmp_path / "multi-events.json"
    events.write_text(json.dumps({"events": [{
        "zone_id": "gate", "zone_ids": ["gate", "yard"],
        "source_time": 0.5, "event_type": "zone_entry",
    }]}), encoding="utf-8")

    report = evaluate_events(truth, events, duration_seconds=10)

    assert report["alerts"] == 2
    assert report["summary"]["true_positives"] == 2


def test_training_cli_rejects_missing_dataset_before_loading_model(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["train", "--data", str(tmp_path / "missing.yaml"), "--weights",
              str(tmp_path / "missing.pt"), "--output-dir", str(tmp_path / "run")])
    assert exc.value.code == 2
    assert "Could not read dataset config" in capsys.readouterr().err
    help_text = parser().format_help()
    assert "train-model" in help_text and "evaluate-models" in help_text


def test_auto_device_falls_back_and_explicit_cuda_fails(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert resolve_device("auto") == ("cpu", "cpu")
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
