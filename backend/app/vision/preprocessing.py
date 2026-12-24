"""Landmark preprocessing for gesture classification (Phase 1).

The SAME code must be used for dataset building, training and real-time inference.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from backend.app.vision.hand_tracker import NUM_LANDMARKS, HandDetection

# Bump when the feature definition changes; model artifacts store the version they were trained with.
PREPROCESSING_VERSION = 1
WRIST = 0
MIDDLE_FINGER_MCP = 9
FEATURE_DIM = NUM_LANDMARKS * 3  # 63
_MIN_SCALE = 1e-6


def normalize_landmarks(landmarks: np.ndarray, frame_size: tuple[int, int], handedness: str | None = None, mirror_left: bool = True) -> np.ndarray:
  """Turn image landmarks into a position-, size- and hand-side-independent feature vector.

  Steps:
    1. Convert x, y (and z, which MediaPipe scales like x) from normalized units to pixel units. Without
       this, x and y would have different scales for a non-square frame and distort the hand shape.
    2. Subtract the wrist, so the hand position in the image no longer matters.
    3. Divide by the wrist -> middle finger MCP distance, so hand size and distance to the camera no longer matter.
    4. If `mirror_left` and the hand is "Left", negate x so left hands look like right hands.

  Args:
    landmarks: (21, 3) array, x/y normalized to the image (0..1), z relative depth.
    frame_size: (width, height) of the image the landmarks were detected in.
    handedness: "Left" or "Right" for the physical hand (as returned by HandTracker on a raw frame).
    mirror_left: mirror left hands into right hands.

  Returns:
    (63,) float32 vector: 21 points x (x, y, z). The wrist is all zeros, the middle finger MCP has norm 1.

  Raises:
    ValueError: invalid shape, non-finite values, invalid frame size, or a degenerate (zero-size) hand.
  """
  pts = np.asarray(landmarks, dtype=np.float64)
  if pts.shape != (NUM_LANDMARKS, 3):
    raise ValueError(f"landmarks must have shape ({NUM_LANDMARKS}, 3), got {pts.shape}")
  if not np.isfinite(pts).all():
    raise ValueError("landmarks contain NaN or infinite values")
  width, height = frame_size
  if width <= 0 or height <= 0:
    raise ValueError(f"frame_size must be positive, got {frame_size}")

  pts = pts * np.array([width, height, width], dtype=np.float64)
  pts = pts - pts[WRIST]
  scale = float(np.linalg.norm(pts[MIDDLE_FINGER_MCP]))
  if scale < _MIN_SCALE:
    raise ValueError("degenerate hand: wrist and middle finger MCP coincide")
  pts = pts / scale
  if mirror_left and handedness == "Left":
    pts[:, 0] = -pts[:, 0]
  return pts.reshape(-1).astype(np.float32)


def hand_features(hand: HandDetection, frame_size: tuple[int, int], mirror_left: bool = True) -> np.ndarray:
  """Feature vector for one detected hand (see `normalize_landmarks`)."""
  return normalize_landmarks(hand.landmarks, frame_size, hand.handedness, mirror_left)


def feature_names() -> Sequence[str]:
  return [f"f{i}" for i in range(FEATURE_DIM)]
