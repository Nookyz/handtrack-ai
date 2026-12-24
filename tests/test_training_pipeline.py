"""End-to-end training on synthetic, clearly separable features. Skipped if PyTorch is not installed."""

import csv
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from backend.app.vision.classifier import GestureClassifier  # noqa: E402
from training import evaluate, train  # noqa: E402
from training.dataset_schema import LABEL_TO_ID, processed_columns  # noqa: E402

CLASSES = ("open_palm", "fist", "peace")
CENTERS = np.random.default_rng(0).normal(size=(len(CLASSES), 63)).astype(np.float32)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
  root = tmp_path_factory.mktemp("train")
  rng = np.random.default_rng(1)
  features, splits = root / "features.csv", root / "splits.json"
  with open(features, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=processed_columns())
    writer.writeheader()
    index = 0
    for session in ("s0", "s1", "s2", "s3", "s4"):
      for center, label in zip(CENTERS, CLASSES):
        for _ in range(20):
          row = {"sample_id": f"{session}-{index:06d}", "session_id": session, "label": label, "label_id": LABEL_TO_ID[label]}
          row.update({f"f{k}": float(v) for k, v in enumerate(center + rng.normal(0, 0.1, 63))})
          writer.writerow(row)
          index += 1
  splits.write_text(json.dumps({"train": ["s0", "s1", "s2"], "val": ["s3"], "test": ["s4"]}), encoding="utf-8")
  data_args = ["--features", str(features), "--splits", str(splits)]
  assert train.main([*data_args, "--out-dir", str(root), "--name", "m", "--epochs", "60"]) == 0
  return root / "m", data_args


def test_artifact_and_metrics(trained):
  model_dir, _ = trained
  assert {p.name for p in model_dir.iterdir()} == {"model.pt", "meta.json", "report-val.md"}
  assert json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))["val"]["macro_f1"] > 0.9


def test_classifier_predicts_and_applies_threshold(trained):
  model_dir, _ = trained
  for center, label in zip(CENTERS, CLASSES):
    assert GestureClassifier(model_dir, threshold=0.5).predict(center).label == label
  assert not GestureClassifier(model_dir, threshold=1.01).predict(CENTERS[0]).accepted
  with pytest.raises(ValueError):
    GestureClassifier(model_dir).predict_proba(np.zeros(10))


def test_evaluate_writes_report(trained):
  model_dir, data_args = trained
  assert evaluate.main(["--model", str(model_dir), "--split", "test", *data_args]) == 0
  assert (model_dir / "report-test.md").is_file()


def test_preprocessing_version_mismatch_is_rejected(trained, tmp_path):
  model_dir, _ = trained
  meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
  meta["preprocessing"]["version"] = 999
  (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
  (tmp_path / "model.pt").write_bytes((model_dir / "model.pt").read_bytes())
  with pytest.raises(ValueError, match="retrain"):
    GestureClassifier(tmp_path)
