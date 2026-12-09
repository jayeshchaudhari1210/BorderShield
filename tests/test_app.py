from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from bordershield.app import _library_files, _store_upload
from bordershield.controller import SessionController
from bordershield.records import Event, Settings
from bordershield.storage import EventRepository, EvidenceManager
from conftest import FakeTracker
from test_pipeline import FakeCamera, await_state

APP = Path(__file__).parents[1] / "src/bordershield/app.py"


def test_setup_initial_state():
    app = AppTest.from_file(str(APP)).run(timeout=15)
    assert not app.exception
    assert app.title[0].value == "BorderShield"
    assert any(widget.label == "Object classes" for widget in app.multiselect)
    assert any(widget.label == "Inference device" for widget in app.selectbox)
    assert any(widget.label == "Input" for widget in app.radio)
    assert any(widget.label == "Model source" for widget in app.radio)
    assert [tab.label for tab in app.tabs] == ["Monitor", "Findings", "Configuration"]
    start = next(button for button in app.button if button.label == "Start monitoring")
    assert start.disabled


def test_upload_is_copied_into_app_storage_and_listed(tmp_path):
    uploaded = SimpleNamespace(
        name="../../presentation.mp4",
        size=12,
        getvalue=lambda: b"video bytes",
    )
    saved = _store_upload(uploaded, "video", tmp_path)
    assert saved.read_bytes() == b"video bytes"
    assert saved.parent == tmp_path / "uploads" / "videos"
    assert saved.name.endswith("-presentation.mp4")
    assert _library_files("video", tmp_path)["uploads/" + saved.name] == saved


def test_upload_rejects_wrong_type_and_oversize(tmp_path):
    wrong_type = SimpleNamespace(name="weights.onnx", size=1, getvalue=lambda: b"x")
    oversized = SimpleNamespace(
        name="clip.mp4",
        size=200 * 1024 * 1024 + 1,
        getvalue=lambda: b"x",
    )
    with pytest.raises(ValueError, match="extensions"):
        _store_upload(wrong_type, "video", tmp_path)
    with pytest.raises(ValueError, match="upload limit"):
        _store_upload(oversized, "video", tmp_path)
    assert not (tmp_path / "uploads").exists()


def test_findings_and_proof_render_on_dashboard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repository = EventRepository("data")
    repository.create_session("session", {
        "session_name": "presentation.mp4",
        "settings": {"source": "/library/presentation.mp4"},
    })
    saved = EvidenceManager(repository).persist(
        Event("session", 1.25, 4, "restricted", 0.88, (0.6, 0.6), 12),
        np.zeros((120, 160, 3), np.uint8),
    )
    repository.finish_session("session", "completed", {"events": 1})
    repository.write_session_findings_log("session")

    app = AppTest.from_file(str(APP)).run(timeout=15)
    assert not app.exception
    assert any(widget.label == "Review session" for widget in app.selectbox)
    assert any(widget.label == "Finding" for widget in app.selectbox)
    assert any(image.value for image in app.image)
    assert saved.snapshot


def test_ui_refresh_preserves_worker(tmp_path, zone):
    controller = SessionController(Settings(0, "fake.pt", str(tmp_path), save_video=False), zone,
                                   source_factory=FakeCamera, tracker_factory=FakeTracker)
    controller.start()
    await_state(controller, {"running"})
    original = controller.thread
    app = AppTest.from_file(str(APP))
    app.session_state["controller"] = controller
    try:
        for _ in range(3):
            app.run(timeout=15)
            assert not app.exception
            assert app.session_state["controller"] is controller
            assert controller.thread is original
    finally:
        assert controller.stop(5)
