import csv
import json

import numpy as np
import pytest

from training.data import load_splits
from training.dataset_schema import LABEL_TO_ID, LABELS, processed_columns
from training.metrics import evaluate_predictions, format_markdown


def _write(tmp_path, sessions=("a", "b", "c"), split=None):
  rows = []
  for s in sessions:
    for i, label in enumerate(("fist", "peace")):
      row = {"sample_id": f"{s}-{i:06d}", "session_id": s, "label": label, "label_id": LABEL_TO_ID[label]}
      row.update({f"f{k}": 0.1 * i for k in range(63)})
      rows.append(row)
  features, splits = tmp_path / "features.csv", tmp_path / "splits.json"
  with open(features, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=processed_columns())
    w.writeheader()
    w.writerows(rows)
  splits.write_text(json.dumps(split or {"train": ["a"], "val": ["b"], "test": ["c"]}), encoding="utf-8")
  return features, splits


def test_load_splits_separates_sessions(tmp_path):
  data = load_splits(*_write(tmp_path))
  assert [len(data[n]) for n in ("train", "val", "test")] == [2, 2, 2]
  assert set(data["test"].sessions) == {"c"} and data["train"].X.shape == (2, 63)


def test_numeric_looking_session_ids_stay_strings(tmp_path):
  data = load_splits(*_write(tmp_path, ("001", "002", "003"), {"train": ["001"], "val": ["002"], "test": ["003"]}))
  assert len(data["train"]) == 2


def test_session_missing_from_split_raises(tmp_path):
  with pytest.raises(ValueError, match="missing from"):
    load_splits(*_write(tmp_path, split={"train": ["a"], "val": ["b"], "test": []}))


def test_session_in_two_splits_raises(tmp_path):
  with pytest.raises(ValueError, match="both"):
    load_splits(*_write(tmp_path, split={"train": ["a", "c"], "val": ["b"], "test": ["c"]}))


def _onehot(ids, confidence=1.0):
  probs = np.full((len(ids), len(LABELS)), (1 - confidence) / (len(LABELS) - 1))
  probs[np.arange(len(ids)), ids] = confidence
  return probs


def test_perfect_predictions_ignore_absent_classes_in_macro():
  y = np.array([1, 1, 3])
  report = evaluate_predictions(y, _onehot(y), LABELS, 0.5)
  assert report["accuracy"] == 1.0 and report["macro_f1"] == 1.0 and report["coverage"] == 1.0
  assert sum(map(sum, report["confusion_matrix"])) == 3


def test_confusion_and_threshold():
  y = np.array([0, 0, 1, 1])
  probs = np.vstack([_onehot([0], 0.9), _onehot([1], 0.4), _onehot([1], 0.9), _onehot([1], 0.9)])
  report = evaluate_predictions(y, probs, LABELS, 0.5)
  assert report["accuracy"] == 0.75 and report["confusion_matrix"][0][1] == 1
  assert report["coverage"] == 0.75 and report["accuracy_accepted"] == 1.0
  assert evaluate_predictions(y, probs, LABELS, 1.01)["accuracy_accepted"] is None
  text = format_markdown(report, "t")
  assert "Confusion matrix" in text and all(label in text for label in LABELS)


def test_empty_set_raises():
  with pytest.raises(ValueError):
    evaluate_predictions(np.array([]), np.zeros((0, len(LABELS))), LABELS, 0.5)
