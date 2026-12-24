"""Gesture classifier: loads a trained model artifact and predicts from normalized features.

Independent of the camera, GStreamer and the web stack.

Artifact directory (written by training/train.py):
  model.pt   state dict of the MLP (loaded with weights_only=True)
  meta.json  class labels, architecture, preprocessing version, training info
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.app.vision.preprocessing import FEATURE_DIM, PREPROCESSING_VERSION

ARTIFACT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class Prediction:
  """Most likely class and its softmax probability. `accepted` is False when confidence < threshold."""

  label: str
  confidence: float
  accepted: bool


class GestureClassifier:
  def __init__(self, model_dir: str | Path, threshold: float | None = None) -> None:
    import torch  # lazy: the module stays importable without torch

    from backend.app.vision.mlp import build_mlp

    directory = Path(model_dir)
    meta_path, weights_path = directory / "meta.json", directory / "model.pt"
    for path in (meta_path, weights_path):
      if not path.is_file():
        raise FileNotFoundError(f"model artifact is incomplete, missing {path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if meta.get("format_version") != ARTIFACT_FORMAT_VERSION:
      raise ValueError(f"unsupported artifact format {meta.get('format_version')!r}, expected {ARTIFACT_FORMAT_VERSION}")
    trained_with = meta.get("preprocessing", {}).get("version")
    if trained_with != PREPROCESSING_VERSION:
      raise ValueError(f"model was trained with preprocessing v{trained_with}, code is v{PREPROCESSING_VERSION}: retrain the model")
    if meta["input_dim"] != FEATURE_DIM:
      raise ValueError(f"model expects {meta['input_dim']} features, code produces {FEATURE_DIM}")

    self._torch = torch
    self.labels: list[str] = list(meta["labels"])
    self.threshold = float(meta["confidence_threshold"] if threshold is None else threshold)
    self.meta = meta
    self._model = build_mlp(meta["input_dim"], meta["hidden"], len(self.labels), meta["dropout"])
    self._model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    self._model.eval()

  def predict_proba(self, features: np.ndarray) -> np.ndarray:
    """Softmax probabilities for one vector (63,) -> (n_classes,) or a batch (n, 63) -> (n, n_classes)."""
    x = np.asarray(features, dtype=np.float32)
    single = x.ndim == 1
    x = x[None, :] if single else x
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM:
      raise ValueError(f"expected features of shape ({FEATURE_DIM},) or (n, {FEATURE_DIM}), got {np.asarray(features).shape}")
    if not np.isfinite(x).all():
      raise ValueError("features contain NaN or infinite values")
    with self._torch.no_grad():
      probs = self._torch.softmax(self._model(self._torch.from_numpy(np.ascontiguousarray(x))), dim=1).numpy()
    return probs[0] if single else probs

  def predict(self, features: np.ndarray) -> Prediction:
    probs = self.predict_proba(np.asarray(features, dtype=np.float32).reshape(-1))
    best = int(np.argmax(probs))
    confidence = float(probs[best])
    return Prediction(self.labels[best], confidence, confidence >= self.threshold)
