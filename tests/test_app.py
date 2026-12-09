from pathlib import Path

from streamlit.testing.v1 import AppTest

from bordershield.controller import SessionController
from bordershield.records import Settings
from conftest import FakeTracker
from test_pipeline import FakeCamera, await_state

APP = Path(__file__).parents[1] / "src/bordershield/app.py"


def test_setup_initial_state():
    app = AppTest.from_file(str(APP)).run(timeout=15)
    assert not app.exception
    assert app.title[0].value == "BorderShield"
    assert any(widget.label == "Object classes" for widget in app.multiselect)
    assert any(widget.label == "Inference device" for widget in app.selectbox)
    start = next(button for button in app.button if button.label == "Start monitoring")
    assert start.disabled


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
