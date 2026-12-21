"""MediaPipe Hand Landmarker wrapper (Phase 1).

Independent of the camera, GStreamer, FastAPI and the classifier: it takes a BGR
frame (numpy array) and returns plain data.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

NUM_LANDMARKS = 21

# Standard MediaPipe hand skeleton (21 connections).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # index
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),  # middle
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),  # ring
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # pinky
    (0, 17),  # palm edge
)


@dataclass(frozen=True)
class HandDetection:
    """One detected hand.

    landmarks: (21, 3) float32. x, y are normalized to the image (0..1, origin top-left);
      z is relative depth (wrist = 0, smaller = closer to the camera).
    world_landmarks: (21, 3) float32, metric coordinates in meters with the origin at the
      hand's approximate geometric center. Already independent of hand position in the image.
    handedness: "Left"/"Right" as predicted for the image that was passed to `detect`. Pass the raw
      (not mirrored) camera frame to get the person's physical hand. A mirrored image gives swapped labels.
    """

    handedness: str
    score: float
    landmarks: np.ndarray
    world_landmarks: np.ndarray

    def mirrored_horizontally(self) -> "HandDetection":
        """Return a copy for a horizontally flipped image (display only). The handedness label is kept."""
        landmarks = self.landmarks.copy()
        landmarks[:, 0] = 1.0 - landmarks[:, 0]
        world = self.world_landmarks.copy()
        world[:, 0] = -world[:, 0]
        return replace(self, landmarks=landmarks, world_landmarks=world)


def _to_array(points: Any) -> np.ndarray:
    return np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)


def convert_result(result: Any) -> list[HandDetection]:
    """Convert a MediaPipe HandLandmarkerResult into HandDetection objects.

    Malformed hands (wrong number of landmarks) are skipped with a warning.
    """
    hands: list[HandDetection] = []
    for i, lms in enumerate(result.hand_landmarks):
        world = result.hand_world_landmarks[i] if i < len(result.hand_world_landmarks) else []
        if len(lms) != NUM_LANDMARKS or len(world) != NUM_LANDMARKS:
            log.warning("Skipping hand %d: expected %d landmarks, got %d image / %d world", i, NUM_LANDMARKS, len(lms), len(world))
            continue
        cats = result.handedness[i] if i < len(result.handedness) else []
        label, score = (cats[0].category_name, float(cats[0].score)) if cats else ("unknown", 0.0)
        hands.append(HandDetection(label, score, _to_array(lms), _to_array(world)))
    return hands


class HandTracker:
    """Hand Landmarker in VIDEO mode (synchronous, tracks between frames)."""

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Hand Landmarker model not found: {path}. Run: python scripts/download_model.py")
        if num_hands < 1:
            raise ValueError("num_hands must be >= 1")

        import mediapipe as mp  # imported lazily so the module is importable without it

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts_ms = -1

    def _next_timestamp_ms(self) -> int:
        """MediaPipe VIDEO mode needs strictly increasing integer timestamps."""
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts_ms:
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def detect(self, frame_bgr: np.ndarray) -> list[HandDetection]:
        """Detect hands in a BGR uint8 frame. Returns [] when no hand is visible."""
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise ValueError(f"Expected HxWx3 uint8 BGR frame, got shape={frame_bgr.shape} dtype={frame_bgr.dtype}")
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        return convert_result(result)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
