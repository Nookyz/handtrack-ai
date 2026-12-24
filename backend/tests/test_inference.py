import os
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.vision.hand_tracker import HandDetection
from backend.app.vision.inference import UNKNOWN, GestureRecognizer, GestureSmoother, latest_model
from backend.app.vision.overlay import draw_label

SIZE = (640, 480)


def _hand(handedness: str = "Right", degenerate: bool = False) -> HandDetection:
  lm = np.full((21, 3), 0.5) if degenerate else np.random.default_rng(0).uniform(0.2, 0.8, (21, 3))
  return HandDetection(handedness, 0.9, lm.astype(np.float32), lm.astype(np.float32))


class FakeClassifier:
  def __init__(self, *labels: str, accepted: bool = True) -> None:
    self.labels, self.accepted = list(labels), accepted

  def predict(self, features: np.ndarray) -> SimpleNamespace:
    assert features.shape == (63,)
    label = self.labels.pop(0) if len(self.labels) > 1 else self.labels[0]
    return SimpleNamespace(label=label, confidence=0.9, accepted=self.accepted)


def test_single_flicker_is_suppressed_and_a_real_change_gets_through():
  s = GestureSmoother(window=5)
  outputs = [s.update(label, 0.9)[0] for label in ["fist", "fist", "fist", "peace", "fist", "peace", "peace", "peace"]]
  assert outputs == [UNKNOWN, UNKNOWN, "fist", "fist", "fist", "fist", "peace", "peace"]


def test_window_of_one_disables_smoothing():
  assert GestureSmoother(window=1).update("rock", 0.8) == ("rock", pytest.approx(0.8))


@pytest.mark.parametrize("window,ratio", [(0, 0.6), (5, 0.5), (5, 1.1)])
def test_invalid_smoother_settings(window, ratio):
  with pytest.raises(ValueError):
    GestureSmoother(window, ratio)


def test_rejected_and_degenerate_predictions_are_unknown():
  rejected = GestureRecognizer(FakeClassifier("fist", accepted=False), window=1)
  assert rejected.process([_hand()], SIZE)[0].label == UNKNOWN
  degenerate = GestureRecognizer(FakeClassifier("fist"), window=1)
  assert degenerate.process([_hand(degenerate=True)], SIZE)[0].label == UNKNOWN


def test_hands_have_separate_histories():
  r = GestureRecognizer(FakeClassifier("fist", "peace", "fist", "peace"), window=2, min_ratio=1.0)
  r.process([_hand("Left"), _hand("Right")], SIZE)
  labels = [g.label for g in r.process([_hand("Left"), _hand("Right")], SIZE)]
  assert labels == ["fist", "peace"]


def test_history_survives_short_dropouts_but_not_long_ones():
  r = GestureRecognizer(FakeClassifier("fist"), window=3, min_ratio=1.0, max_missing=2)
  for _ in range(3):
    r.process([_hand()], SIZE)
  r.process([], SIZE)
  assert r.process([_hand()], SIZE)[0].label == "fist"
  for _ in range(3):
    r.process([], SIZE)
  assert r.process([_hand()], SIZE)[0].label == UNKNOWN


def test_latest_model_picks_newest(tmp_path):
  assert latest_model(tmp_path) is None
  for i, name in enumerate(("b-old", "a-new")):
    (tmp_path / name).mkdir()
    (tmp_path / name / "meta.json").write_text("{}", encoding="utf-8")
    os.utime(tmp_path / name / "meta.json", (1000 + i, 1000 + i))
  assert latest_model(tmp_path).name == "a-new"


def test_draw_label_stays_inside_frame():
  frame = np.zeros((480, 640, 3), dtype=np.uint8)
  draw_label(frame, _hand(), "fist 99%")
  assert frame.any()
