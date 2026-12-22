"""Drawing helpers for hand landmarks (OpenCV)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from backend.app.vision.hand_tracker import HAND_CONNECTIONS, HandDetection

_LINE_COLORS = {"Left": (255, 128, 0), "Right": (0, 200, 0)}  # BGR
_LINE_DEFAULT = (180, 180, 180)
_POINT = (0, 0, 255)


def draw_hands(frame: np.ndarray, hands: Sequence[HandDetection]) -> None:
    """Draw skeleton and landmarks in place. Landmarks are normalized to the frame size."""
    h, w = frame.shape[:2]
    for hand in hands:
        color = _LINE_COLORS.get(hand.handedness, _LINE_DEFAULT)
        pts = np.stack([hand.landmarks[:, 0] * w, hand.landmarks[:, 1] * h], axis=1).round().astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(frame, (int(x), int(y)), 4, _POINT, -1, cv2.LINE_AA)
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        cv2.putText(frame, f"{hand.handedness} {hand.score:.2f}", (max(x0, 0), max(y0 - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
