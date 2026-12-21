"""The live camera reader, tested with a fake camera (no webcam needed)."""
import time

import numpy as np

from pathsense.app import CameraSource


class SlowFakeCamera:
    """Like a real webcam: the first frame arrives only after a warm-up delay."""

    def __init__(self, warmup_s=0.8, fps=30):
        self.t0, self.warmup, self.dt, self.n = time.perf_counter(), warmup_s, 1 / fps, 0

    def isOpened(self):
        return True

    def read(self):
        if time.perf_counter() - self.t0 < self.warmup:
            time.sleep(0.01)
            return False, None
        time.sleep(self.dt)
        self.n += 1
        return True, np.full((720, 1280, 3), self.n % 255, np.uint8)

    def release(self):
        pass


def test_first_read_waits_for_the_camera_to_warm_up():
    src = CameraSource(0, 1280, 720, cap=SlowFakeCamera(warmup_s=0.8))
    try:
        got = src.read(-1)                    # the app's first call
        assert got is not None, "must wait for the first frame, not give up at once"
        frame, t, seq = got
        assert frame.shape == (720, 1280, 3) and seq >= 1
        nxt = src.read(seq)                   # the next call returns a NEWER frame
        assert nxt is not None and nxt[2] > seq
    finally:
        src.close()


def test_read_gives_up_when_the_camera_sends_nothing():
    src = CameraSource(0, 1280, 720, cap=SlowFakeCamera(warmup_s=60))
    try:
        t0 = time.perf_counter()
        assert src.read(-1) is None
        assert 4.5 < time.perf_counter() - t0 < 7.0
    finally:
        src.close()
