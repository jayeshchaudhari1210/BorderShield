import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bordershield.dataset_validation import validate_dataset
from bordershield.dataset_preparation import prepare_dataset
from bordershield.benchmark import compare_models
from bordershield.cli import main
from bordershield.frame_annotation import annotate_frames
from bordershield.frame_extraction import extract_frames
from bordershield.model_workflow import evaluate_models, train_model
from bordershield.records import Settings
from bordershield.vision import VideoInput, YoloTracker
from conftest import FakeTracker


class CaptureWithoutTiming:
    def __init__(self, source):
        self.index = 0
        self.closed = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 0.0

    def read(self):
        self.index += 1
        return (True, np.zeros((120, 160, 3), np.uint8)) if self.index < 4 else (False, None)

    def release(self):
        self.closed = True


def test_missing_timing_requires_override(tmp_path, monkeypatch):
    file = tmp_path / "video.avi"
    file.touch()
    monkeypatch.setattr(cv2, "VideoCapture", CaptureWithoutTiming)
    source = VideoInput(str(file))
    try:
        assert source.read().source_time == 0
        with pytest.raises(ValueError, match="FPS override"):
            source.read()
    finally:
        source.close()
    assert source.cap.closed
    source = VideoInput(str(file), 12)
    try:
        assert [source.read().source_time for _ in range(3)] == pytest.approx([0, 1/12, 2/12])
    finally:
        source.close()


def test_explicit_fps_overrides_source_timing(clip):
    source = VideoInput(str(clip), 20)
    try:
        assert [source.read().source_time for _ in range(3)] == pytest.approx([0, .05, .1])
    finally:
        source.close()


def test_cpu_budget_applies_after_library_setup_without_repeated_resets(monkeypatch):
    calls = []
    runtime = SimpleNamespace(get_num_threads=lambda: 7, set_num_threads=calls.append)
    monkeypatch.setitem(sys.modules, "torch", runtime)
    tracker = object.__new__(YoloTracker)
    tracker.settings = Settings("clip.avi", "local.pt", cpu_threads=2)
    tracker._configure_cpu(SimpleNamespace(device=SimpleNamespace(type="cpu")))
    assert calls == [2]
    runtime.get_num_threads = lambda: 2
    tracker._configure_cpu(SimpleNamespace(device=SimpleNamespace(type="cpu")))
    tracker._configure_cpu(SimpleNamespace(device=SimpleNamespace(type="cuda")))
    assert calls == [2]


def test_camera_disconnect_and_failed_open(monkeypatch):
    class Disconnected(CaptureWithoutTiming):
        def read(self):
            return False, None
    monkeypatch.setattr(cv2, "VideoCapture", Disconnected)
    source = VideoInput(0)
    try:
        with pytest.raises(OSError, match="Camera disconnected"):
            source.read()
    finally:
        source.close()
    instances = []
    class FailedOpen(Disconnected):
        def __init__(self, src):
            super().__init__(src)
            instances.append(self)
        def isOpened(self):
            return False
    monkeypatch.setattr(cv2, "VideoCapture", FailedOpen)
    with pytest.raises(OSError, match="Could not open"):
        VideoInput(0)
    assert instances[-1].closed


def test_model_comparison_same_inputs_and_warmup(clip, tmp_path, monkeypatch):
    calls = []
    class ComparedTracker(FakeTracker):
        def __init__(self, settings):
            super().__init__(settings)
            self.seen = []
            calls.append(self)
        def infer(self, image):
            self.seen.append(round(float(image.mean())))
            return super().infer(image)
    monkeypatch.setattr("bordershield.benchmark.YoloTracker", ComparedTracker)
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    a.write_bytes(b"model a")
    b.write_bytes(b"model b")
    result = compare_models(str(clip), [str(a), str(b)], frames=5, warmup=2)
    assert calls[0].seen == calls[1].seen
    assert calls[0].seen == pytest.approx([0, 0, 0, 10, 20, 30, 40], abs=2)  # MJPEG is lossy.
    assert all(t.closed and t.resets == 1 for t in calls)
    assert [r["frames"] for r in result["results"]] == [5, 5]
    assert "no accuracy ranking" in result["evaluation"]
    assert all(r["inference_fps"] > 0 for r in result["results"])


def test_cli_export_and_invalid_geometry(tmp_path, capsys):
    assert main(["export", "--data-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == []
    bad = tmp_path / "bad.json"
    bad.write_text('{"vertices": []}')
    with pytest.raises(SystemExit) as exc:
        main(["run", "--video", "video.avi", "--weights", "missing.pt", "--zone", str(bad)])
    assert exc.value.code == 2


def test_zone_loader_rejects_duplicate_zone_ids(tmp_path):
    zones = tmp_path / "zones.json"
    zones.write_text(json.dumps({"zones": [
        {"zone_id": "same", "vertices": [[0, 0], [1, 0], [1, 1]]},
        {"zone_id": "same", "vertices": [[0, 0], [1, 0], [1, 1]]},
    ]}))
    with pytest.raises(ValueError, match="unique"):
        from bordershield.geometry import Zone

        Zone.load_many(zones)


def test_score_events_matches_alerts_by_zone_and_writes_report(tmp_path, capsys):
    truth = tmp_path / "truth.csv"
    truth.write_text("zone_id,entry_time_seconds\nwest,1.0\nwest,4.0\neast,2.0\n")
    events = tmp_path / "events.json"
    events.write_text(json.dumps({"events": [
        {"zone_id": "west", "source_time": 1.2},
        {"zone_id": "west", "source_time": 1.3},
        {"zone_id": "east", "source_time": 1.1},
        {"zone_id": "east", "source_time": 3.0},
    ]}))
    output = tmp_path / "metrics.json"
    assert main(["score-events", "--truth", str(truth), "--events", str(events),
                 "--duration-seconds", "10", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["summary"]["true_positives"] == 1
    assert result["summary"]["false_positives"] == 3
    assert result["summary"]["false_negatives"] == 2
    assert result["by_zone"]["west"]["mean_alert_delay_seconds"] == pytest.approx(.2)
    assert json.loads(capsys.readouterr().out)["alerts"] == 4


def test_score_events_rejects_out_of_range_ground_truth(tmp_path):
    from bordershield.event_evaluation import evaluate_events

    truth = tmp_path / "truth.csv"
    truth.write_text("zone_id,entry_time_seconds\nwest,11\n")
    events = tmp_path / "events.json"
    events.write_text('{"events":[]}')
    with pytest.raises(ValueError, match="in-range"):
        evaluate_events(truth, events, duration_seconds=10)


def test_dataset_validator_accepts_person_boxes_and_empty_negative_labels(tmp_path, capsys):
    root = tmp_path / "dataset"
    for split_index, split in enumerate(("train", "val", "test")):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        image = np.full((40, 60, 3), split_index, dtype=np.uint8)
        assert cv2.imwrite(str(image_dir / "person.jpg"), image)
        assert cv2.imwrite(str(image_dir / "empty.jpg"), np.full_like(image, 127 + split_index))
        (label_dir / "person.txt").write_text("0 0.5 0.5 0.4 0.6\n")
        (label_dir / "empty.txt").write_text("")
    config = root / "data.yaml"
    config.write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n"
    )
    result = validate_dataset(config)
    assert result["valid"], result["issues"]
    assert result["splits"]["train"] == {
        "images": 2, "labels": 2, "empty_labels": 1, "boxes": 1,
    }
    assert main(["check-dataset", "--data", str(config)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]


@pytest.mark.parametrize("label", [
    "1 0.5 0.5 0.4 0.4",
    "0 0.9 0.5 0.4 0.4",
    "0 nan 0.5 0.4 0.4",
    "0 0.5 0.5 0.4",
])
def test_dataset_validator_rejects_bad_yolo_labels(tmp_path, label):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "one.jpg"), np.zeros((40, 60, 3), dtype=np.uint8))
        (label_dir / "one.txt").write_text(label)
    config = root / "data.yaml"
    config.write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n"
    )
    result = validate_dataset(config)
    assert not result["valid"]
    assert result["issues"]


def test_dataset_validator_detects_exact_cross_split_duplicate(tmp_path):
    root = tmp_path / "dataset"
    pixels = np.zeros((40, 60, 3), dtype=np.uint8)
    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "one.jpg"), pixels)
        (label_dir / "one.txt").write_text("")
    config = root / "data.yaml"
    config.write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n"
    )
    result = validate_dataset(config)
    assert not result["valid"]
    assert any("exact duplicate image" in issue for issue in result["issues"])


def test_extract_frames_writes_pending_annotation_manifest(clip, tmp_path, capsys):
    output = tmp_path / "session-01-frames"
    assert main(["extract-frames", "--video", str(clip), "--output-dir", str(output),
                 "--interval-seconds", "0.5", "--max-frames", "3"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames_extracted"] == 3
    assert report["annotation_status"] == "pending"
    assert "not been annotated" in report["warning"]
    session = json.loads((output / "session.json").read_text())
    assert session["frames_extracted"] == 3
    assert session["source_sha256"]
    with (output / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [float(row["source_time_seconds"]) for row in rows] == [0.0, 0.5, 1.0]
    assert all(row["annotation_status"] == "pending" for row in rows)
    assert all((output / row["image"]).is_file() for row in rows)
    with pytest.raises(FileExistsError, match="already exists"):
        extract_frames(clip, output)


def test_extract_frames_rejects_invalid_sampling_interval(clip, tmp_path):
    with pytest.raises(ValueError, match="interval"):
        extract_frames(clip, tmp_path / "invalid", interval_seconds=0)


def test_frame_annotator_writes_yolo_box_and_reviewed_negative(clip, tmp_path, monkeypatch):
    output = tmp_path / "frames"
    extract_frames(clip, output, interval_seconds=0.5, max_frames=2)
    keys = iter([ord("a"), ord("s"), ord("e")])
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *args: next(keys))
    monkeypatch.setattr(cv2, "selectROI", lambda *args, **kwargs: (10, 20, 40, 60))

    result = annotate_frames(output)
    assert result == {"reviewed": 2, "pending": 0, "quit": False, "labels_dir": str(output / "labels")}
    labels = sorted((output / "labels").glob("*.txt"))
    assert len(labels) == 2
    assert labels[0].read_text() == "0 0.187500 0.416667 0.250000 0.500000\n"
    assert labels[1].read_text() == ""
    with (output / "manifest.csv").open(newline="") as handle:
        statuses = [row["annotation_status"] for row in csv.DictReader(handle)]
    assert statuses == ["annotated", "reviewed_empty"]


def test_frame_annotator_does_not_save_unreviewed_frames(clip, tmp_path, monkeypatch):
    output = tmp_path / "frames"
    extract_frames(clip, output, interval_seconds=0.5, max_frames=2)
    keys = iter([ord("q")])
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *args: next(keys))
    result = annotate_frames(output)
    assert result["reviewed"] == 0
    assert result["pending"] == 2
    assert not list((output / "labels").glob("*.txt"))


def _annotated_session(root, name, pixel):
    session = root / name
    image_dir = session / "images"
    label_dir = session / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir()
    image_path = image_dir / "frame-00000000.jpg"
    assert cv2.imwrite(str(image_path), np.full((40, 60, 3), pixel, dtype=np.uint8))
    label_path = label_dir / "frame-00000000.txt"
    label_path.write_text("0 0.5 0.5 0.4 0.6\n")
    (session / "manifest.csv").write_text(
        "image,frame_index,source_time_seconds,image_sha256,annotation_status\n"
        f"images/{image_path.name},0,0.0,testhash,annotated\n"
    )
    return session


def test_prepare_dataset_keeps_recording_sessions_in_distinct_splits(tmp_path):
    sessions = [
        _annotated_session(tmp_path, "day-one-train", 10),
        _annotated_session(tmp_path, "day-two-val", 20),
        _annotated_session(tmp_path, "day-three-test", 30),
    ]
    output = tmp_path / "prepared"
    report = prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], output)
    assert report["splits"]["train"]["sessions"] == 1
    assert report["splits"]["train"]["person_boxes"] == 1
    assert validate_dataset(output / "data.yaml")["valid"]
    assert (output / "images" / "train" / sessions[0].name / "frame-00000000.jpg").is_file()
    assert (output / "labels" / "test" / sessions[2].name / "frame-00000000.txt").is_file()
    assert (output / "provenance" / "train" / sessions[0].name / "manifest.csv").is_file()
    assert (output / "provenance" / "test" / sessions[2].name / "session.json").is_file()
    assert main(["prepare-dataset", "--train", str(sessions[0]), "--val", str(sessions[1]),
                 "--test", str(sessions[2]), "--output-dir", str(tmp_path / "via-cli")]) == 0
    with pytest.raises(FileExistsError, match="already exists"):
        prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], output)


def test_prepare_dataset_refuses_pending_frames_before_creating_output(tmp_path):
    sessions = [
        _annotated_session(tmp_path, "train", 10),
        _annotated_session(tmp_path, "val", 20),
        _annotated_session(tmp_path, "test", 30),
    ]
    manifest = sessions[0] / "manifest.csv"
    manifest.write_text(manifest.read_text().replace("annotated", "pending"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="pending annotation"):
        prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], output)
    assert not output.exists()


def test_prepare_dataset_rejects_reusing_one_session_for_multiple_splits(tmp_path):
    sessions = [
        _annotated_session(tmp_path, "train", 10),
        _annotated_session(tmp_path, "val", 20),
        _annotated_session(tmp_path, "test", 30),
    ]
    with pytest.raises(ValueError, match="exactly one split"):
        prepare_dataset([sessions[0]], [sessions[0]], [sessions[2]], tmp_path / "not-created")


def test_evaluate_models_runs_all_checkpoints_on_same_test_split(tmp_path, monkeypatch):
    from bordershield.dataset_preparation import prepare_dataset

    sessions = [_annotated_session(tmp_path, name, pixel)
                for name, pixel in (("train", 10), ("val", 20), ("test", 30))]
    data = prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], tmp_path / "data")["data_yaml"]
    weights = [tmp_path / "base.pt", tmp_path / "tuned.pt"]
    for path in weights:
        path.write_bytes(path.name.encode())
    calls = []

    class FakeModel:
        def __init__(self, path):
            self.path = path
        def val(self, **kwargs):
            calls.append((self.path, kwargs))
            return SimpleNamespace(results_dict={"metrics/precision(B)": 0.75, "metrics/recall(B)": float("nan")})

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))
    output = tmp_path / "metrics.json"
    report = evaluate_models(data, weights, output)
    assert len(calls) == 2
    assert all(call[1]["split"] == "test" for call in calls)
    assert all(call[1]["data"] == str(Path(data).resolve()) for call in calls)
    assert report["results"][0]["metrics"]["metrics/precision(B)"] == .75
    assert report["results"][0]["metrics"]["metrics/recall(B)"] is None
    assert json.loads(output.read_text())["split"] == "test"


def test_evaluate_models_can_measure_development_validation_split(tmp_path, monkeypatch):
    sessions = [_annotated_session(tmp_path, name, pixel)
                for name, pixel in (("train", 10), ("val", 20), ("test", 30))]
    data = prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], tmp_path / "data")["data_yaml"]
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"weights")
    calls = []

    class FakeModel:
        def __init__(self, path):
            pass
        def val(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(results_dict={"metric": 1})

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))
    result = evaluate_models(data, [weights], tmp_path / "val.json", split="val")
    assert calls[0]["split"] == "val"
    assert result["split"] == "val"


def test_train_model_saves_best_checkpoint_and_summary(tmp_path, monkeypatch):
    sessions = [_annotated_session(tmp_path, name, pixel)
                for name, pixel in (("train", 10), ("val", 20), ("test", 30))]
    data = prepare_dataset([sessions[0]], [sessions[1]], [sessions[2]], tmp_path / "data")["data_yaml"]
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"weights")

    class FakeModel:
        def __init__(self, path):
            self.path = path
        def train(self, **kwargs):
            output = Path(kwargs["project"]) / kwargs["name"] / "weights"
            output.mkdir(parents=True)
            (output / "best.pt").write_bytes(b"fine-tuned")
            return SimpleNamespace(results_dict={"metrics/recall(B)": .8})

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeModel))
    output = tmp_path / "runs" / "trial-1"
    report = train_model(data, weights, output)
    assert Path(report["best_weights"]).is_file()
    assert json.loads((output / "training-summary.json").read_text())["warning"].startswith("Evaluate")


def test_workflow_menu_can_exit_without_running_a_command(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "0")
    assert main(["menu"]) == 0
    assert "BorderShield — local project workflow" in capsys.readouterr().out


def test_evaluation_rejects_split_other_than_val_or_test(tmp_path):
    with pytest.raises(ValueError, match="split"):
        evaluate_models(tmp_path / "not-needed.yaml", [tmp_path / "weights.pt"],
                        tmp_path / "report.json", split="train")


def test_engine_imports_do_not_load_vision_runtime():
    command = "import sys; import bordershield, bordershield.cli, bordershield.controller; assert all(n not in sys.modules for n in ['cv2', 'torch', 'ultralytics', 'streamlit'])"
    result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
