"""Bounded, short-lived live-camera preview for the Streamlit setup screen."""
from threading import Condition, Thread
from time import monotonic

from .vision import VideoInput


class LiveCameraPreview:
    def __init__(self, camera_index: int, *, source_factory=VideoInput,
                 idle_seconds: float = 12.0):
        self.camera_index = camera_index
        self.source_factory = source_factory
        self.idle_seconds = idle_seconds
        self.condition = Condition()
        self.latest = None
        self.error: str | None = None
        self.state = "connecting"
        self.paused = False
        self.stop_requested = False
        self.source = None
        self.last_touch = monotonic()
        self.thread = Thread(target=self._run, name=f"bordershield-preview-{camera_index}", daemon=True)
        self.thread.start()

    def snapshot(self):
        with self.condition:
            self.last_touch = monotonic()
            frame = self.latest.copy() if self.latest is not None else None
            return self.state, frame, self.error

    def pause(self):
        with self.condition:
            if self.latest is None:
                return False
            self.paused = True
            self.state = "paused"
            return True

    def resume(self):
        with self.condition:
            self.paused = False
            if self.latest is not None and self.state != "failed":
                self.state = "running"
            self.last_touch = monotonic()

    def close(self, timeout: float = 2.0) -> bool:
        with self.condition:
            self.stop_requested = True
            source = self.source
            self.condition.notify_all()
        if source is not None:
            source.close()
        self.thread.join(timeout)
        return not self.thread.is_alive()

    def _run(self):
        source = None
        try:
            source = self.source_factory(self.camera_index)
            with self.condition:
                self.source = source
            while True:
                with self.condition:
                    if self.stop_requested or monotonic() - self.last_touch > self.idle_seconds:
                        break
                frame = source.read()
                if frame is None:
                    raise OSError("Camera preview ended without a frame")
                with self.condition:
                    if not self.paused:
                        self.latest = frame.image.copy()
                        self.state = "running"
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "failed"
                self.condition.notify_all()
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception as exc:
                    with self.condition:
                        self.error = self.error or f"Could not close camera preview: {exc}"
                        self.state = "failed"
            with self.condition:
                self.source = None
                if self.state != "failed":
                    self.state = "closed"
                self.condition.notify_all()
