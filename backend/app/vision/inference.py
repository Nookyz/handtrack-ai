"""Real-time gesture recognition: features -> classifier -> temporal smoothing.

Independent of the camera and the web stack. The classifier only needs a `predict(features)` method.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.vision.hand_tracker import HandDetection
from backend.app.vision.preprocessing import hand_features

UNKNOWN = "unknown"


@dataclass(frozen=True)
class HandGesture:
  hand: HandDetection
  label: str  # smoothed label, or "unknown"
  confidence: float  # mean confidence of the frames that voted for the label (0 for "unknown")


class GestureSmoother:
  """Majority vote over the last `window` frames of one hand, to stop the label from flickering."""

  def __init__(self, window: int = 7, min_ratio: float = 0.6) -> None:
    if window < 1 or not 0.5 < min_ratio <= 1.0:
      raise ValueError("window must be >= 1 and min_ratio in (0.5, 1]")
    self._history: deque[tuple[str, float]] = deque(maxlen=window)
    self._needed = math.ceil(window * min_ratio)

  def update(self, label: str, confidence: float) -> tuple[str, float]:
    self._history.append((label, confidence))
    winner, votes = Counter(name for name, _ in self._history).most_common(1)[0]
    if winner == UNKNOWN or votes < self._needed:
      return UNKNOWN, 0.0
    return winner, sum(c for name, c in self._history if name == winner) / votes


class GestureRecognizer:
  """Classifies every detected hand and keeps a separate smoother per hand (Left/Right)."""

  def __init__(self, classifier: Any, window: int = 7, min_ratio: float = 0.6, max_missing: int = 5) -> None:
    GestureSmoother(window, min_ratio)  # validate settings early
    self._classifier = classifier
    self._window, self._min_ratio, self._max_missing = window, min_ratio, max_missing
    self._smoothers: dict[str, GestureSmoother] = {}
    self._missing: dict[str, int] = {}

  def process(self, hands: Sequence[HandDetection], frame_size: tuple[int, int]) -> list[HandGesture]:
    """`hands` must come from the raw (not mirrored) frame of size (width, height)."""
    results: list[HandGesture] = []
    seen: Counter[str] = Counter()
    active: set[str] = set()
    for hand in hands:
      key = f"{hand.handedness}#{seen[hand.handedness]}"  # two hands may get the same label
      seen[hand.handedness] += 1
      active.add(key)
      self._missing[key] = 0
      smoother = self._smoothers.setdefault(key, GestureSmoother(self._window, self._min_ratio))
      try:
        prediction = self._classifier.predict(hand_features(hand, frame_size))
        label, confidence = (prediction.label, prediction.confidence) if prediction.accepted else (UNKNOWN, 0.0)
      except ValueError:  # degenerate hand: no usable features
        label, confidence = UNKNOWN, 0.0
      label, confidence = smoother.update(label, confidence)
      results.append(HandGesture(hand, label, confidence))

    for key in [k for k in self._smoothers if k not in active]:
      self._missing[key] += 1
      if self._missing[key] > self._max_missing:  # the hand is really gone: forget its history
        del self._smoothers[key], self._missing[key]
    return results


def latest_model(models_dir: str | Path) -> Path | None:
  """Newest artifact folder (by modification time of meta.json), or None."""
  metas = sorted(Path(models_dir).glob("*/meta.json"), key=lambda p: p.stat().st_mtime)
  return metas[-1].parent if metas else None
