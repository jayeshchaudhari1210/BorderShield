import json
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bordershield.benchmark import compare_models
from bordershield.cli import main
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


def test_tracker_resolves_selected_class_names_from_model_metadata(tmp_path, monkeypatch):
    class Model:
        names = {0: "person", 2: "car"}

        def add_callback(self, *_):
            pass

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"local checkpoint")
    monkeypatch.setitem(sys.modules, "torch",
                        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "ultralytics",
                        SimpleNamespace(YOLO=lambda _: Model()))
    settings = Settings("clip.avi", str(weights), str(tmp_path / "data"),
                        class_names=("car", "person"))
    tracker = YoloTracker(settings)
    assert tracker.class_ids == [2, 0]
    assert tracker.names == {0: "person", 2: "car"}

    missing = Settings("clip.avi", str(weights), str(tmp_path / "data"),
                       class_names=("dog",))
    with pytest.raises(ValueError, match="missing from model weights: dog"):
        YoloTracker(missing)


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


def test_camera_requests_single_frame_buffer(monkeypatch):
    calls = []

    class BufferedCapture(CaptureWithoutTiming):
        def set(self, property_id, value):
            calls.append((property_id, value))
            return True

    monkeypatch.setattr(cv2, "VideoCapture", BufferedCapture)
    source = VideoInput(0)
    source.close()
    assert calls == [(cv2.CAP_PROP_BUFFERSIZE, 1)]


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
    assert all(r["model_load_seconds"] >= 0 and r["warmup_seconds"] >= 0
               for r in result["results"])
    assert all(r["class_observations"] == {"person": 5} for r in result["results"])
    assert all(0 < r["frame_latency_ms"]["p50"] <= r["frame_latency_ms"]["p95"]
               <= r["frame_latency_ms"]["max"] for r in result["results"])


def test_cli_export_and_invalid_geometry(tmp_path, capsys):
    assert main(["export", "--data-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["events"] == []
    bad = tmp_path / "bad.json"
    bad.write_text('{"vertices": []}')
    with pytest.raises(SystemExit) as exc:
        main(["run", "--video", "video.avi", "--weights", "missing.pt", "--zone", str(bad)])
    assert exc.value.code == 2


def test_engine_imports_do_not_load_vision_runtime():
    command = "import sys; import bordershield, bordershield.cli, bordershield.controller; assert all(n not in sys.modules for n in ['cv2', 'torch', 'ultralytics', 'streamlit'])"
    result = subprocess.run([sys.executable, "-c", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
