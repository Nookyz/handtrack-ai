"""Threaded camera capture that keeps only the newest frame (latest-frame policy)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


class CameraCapture:
    """Reads frames from an OpenCV-like capture object in a background thread.

    The consumer always gets the newest frame; older frames are dropped instead of queued, so slow
    processing never builds a backlog. The capture object only needs `read()` and `release()`.
    """

    def __init__(self, cap: Any, max_consecutive_failures: int = 30) -> None:
        self._cap = cap
        self._max_failures = max_consecutive_failures
        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._closed = False
        self._error: str | None = None
        self._stamps: deque[float] = deque(maxlen=60)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("CameraCapture already started")
        self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        failures = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    failures += 1
                    log.warning("Frame read failed (%d/%d)", failures, self._max_failures)
                    if failures >= self._max_failures:
                        with self._cond:
                            self._error = f"{failures} consecutive frame read failures"
                        return
                    time.sleep(0.01)
                    continue
                failures = 0
                with self._cond:
                    self._frame = frame
                    self._seq += 1
                    self._stamps.append(time.perf_counter())
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 - surface any camera error to the consumer
            log.exception("Camera capture thread crashed")
            with self._cond:
                self._error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._cond:
                self._closed = True
                self._cond.notify_all()

    def read(self, last_seq: int = 0, timeout: float = 1.0) -> tuple[np.ndarray, int] | None:
        """Wait for a frame newer than `last_seq`. Returns (frame, seq), or None on timeout or failure.

        `seq - last_seq - 1` is the number of frames dropped since the previous call.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq or self._closed, timeout)
            if self._seq > last_seq and self._frame is not None:
                return self._frame, self._seq
            return None

    @property
    def capture_fps(self) -> float:
        """Measured rate of frames delivered by the camera (not the requested one)."""
        with self._cond:
            stamps = list(self._stamps)
        if len(stamps) < 2 or stamps[-1] == stamps[0]:
            return 0.0
        return (len(stamps) - 1) / (stamps[-1] - stamps[0])

    @property
    def error(self) -> str | None:
        with self._cond:
            return self._error

    @property
    def frames_captured(self) -> int:
        with self._cond:
            return self._seq

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                log.warning("Capture thread did not stop within 2 s; releasing the camera anyway")
        self._cap.release()
