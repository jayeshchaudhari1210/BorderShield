from time import monotonic, sleep

import numpy as np

from bordershield.camera_preview import LiveCameraPreview
from bordershield.records import Frame


class FakeCamera:
    def __init__(self, *_):
        self.closed = False
        self.index = 0

    def read(self):
        sleep(0.001)
        self.index += 1
        return Frame(self.index, self.index / 30, "test", np.full((8, 8, 3), self.index, np.uint8))

    def close(self):
        self.closed = True


def _wait(preview, condition, timeout=2):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        result = preview.snapshot()
        if condition(result):
            return result
        sleep(0.01)
    raise AssertionError(f"Preview did not reach expected state: {preview.snapshot()[:1]}")


def test_camera_preview_is_bounded_pauseable_and_closes_cleanly():
    cameras = []

    def factory(index):
        camera = FakeCamera(index)
        cameras.append(camera)
        return camera

    preview = LiveCameraPreview(3, source_factory=factory)
    _wait(preview, lambda item: item[1] is not None and int(item[1][0, 0, 0]) >= 3)
    assert preview.pause()
    paused = preview.snapshot()[1]
    sleep(0.02)
    assert np.array_equal(preview.snapshot()[1], paused)
    preview.resume()
    _wait(preview, lambda item: item[0] == "running" and not np.array_equal(item[1], paused))
    assert preview.close()
    assert cameras[0].closed
    assert preview.snapshot()[0] == "closed"


def test_camera_preview_surfaces_open_errors():
    def fail(_):
        raise OSError("camera busy")

    preview = LiveCameraPreview(0, source_factory=fail)
    state, frame, error = _wait(preview, lambda item: item[0] == "failed")
    assert state == "failed"
    assert frame is None
    assert "camera busy" in error
    assert preview.close()
