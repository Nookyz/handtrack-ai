import time

import numpy as np

from backend.app.capture.camera import CameraCapture


class FakeCap:
    def __init__(self, frames: int | None = None, fail: bool = False, delay: float = 0.002) -> None:
        self.frames, self.fail, self.delay, self.released, self.count = frames, fail, delay, False, 0

    def read(self):
        time.sleep(self.delay)
        if self.fail or (self.frames is not None and self.count >= self.frames):
            return False, None
        self.count += 1
        return True, np.full((4, 4, 3), self.count % 255, dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def test_read_returns_increasing_sequence_and_releases():
    cap = FakeCap()
    cam = CameraCapture(cap)
    cam.start()
    first = cam.read(0, timeout=2)
    second = cam.read(first[1], timeout=2)
    cam.stop()
    assert first is not None and second is not None and second[1] > first[1]
    assert cap.released


def test_slow_consumer_gets_latest_frame_and_drops_old_ones():
    cam = CameraCapture(FakeCap())
    cam.start()
    first = cam.read(0, timeout=2)
    time.sleep(0.1)  # consumer is busy; the camera keeps producing
    second = cam.read(first[1], timeout=2)
    cam.stop()
    assert second[1] - first[1] > 1  # frames in between were dropped, not queued


def test_capture_fps_is_measured():
    cam = CameraCapture(FakeCap(delay=0.005))
    cam.start()
    time.sleep(0.2)
    fps = cam.capture_fps
    cam.stop()
    assert 20 < fps < 400


def test_failures_set_error_and_read_returns_none():
    cam = CameraCapture(FakeCap(fail=True), max_consecutive_failures=3)
    cam.start()
    assert cam.read(0, timeout=2) is None
    assert cam.error is not None
    cam.stop()


def test_double_start_raises():
    cam = CameraCapture(FakeCap())
    cam.start()
    try:
        cam.start()
        raised = False
    except RuntimeError:
        raised = True
    finally:
        cam.stop()
    assert raised
