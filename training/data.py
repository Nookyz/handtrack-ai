"""Load processed features and the session-based split (see docs/dataset.md)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.vision.preprocessing import FEATURE_DIM
from training.dataset_schema import LABEL_TO_ID, processed_columns
from training.splits import SPLIT_NAMES


@dataclass(frozen=True)
class SplitData:
  X: np.ndarray  # (n, 63) float32
  y: np.ndarray  # (n,) int64 label ids
  sessions: np.ndarray  # (n,) session id per sample

  def __len__(self) -> int:
    return len(self.y)


def load_splits(features_path: str | Path, splits_path: str | Path) -> dict[str, SplitData]:
  """Return {"train": ..., "val": ..., "test": ...}. Raises ValueError for inconsistent files."""
  df = pd.read_csv(features_path, dtype={"sample_id": str, "session_id": str, "label": str})
  if list(df.columns) != processed_columns():
    raise ValueError(f"{features_path} does not match the processed schema; rebuild it with training/build_dataset.py")
  meta = json.loads(Path(splits_path).read_text(encoding="utf-8"))

  session_to_split: dict[str, str] = {}
  for name in SPLIT_NAMES:
    for session in meta[name]:
      if session in session_to_split:
        raise ValueError(f"session {session!r} is in both {session_to_split[session]!r} and {name!r}")
      session_to_split[session] = name
  unknown = sorted(set(df["session_id"]) - set(session_to_split))
  if unknown:
    raise ValueError(f"sessions missing from {splits_path}: {', '.join(unknown)}. Rebuild with training/build_dataset.py")

  if (df["label"].map(LABEL_TO_ID) != df["label_id"]).any():
    raise ValueError("label and label_id columns disagree")
  X = df[[f"f{i}" for i in range(FEATURE_DIM)]].to_numpy(dtype=np.float32)
  if not np.isfinite(X).all():
    raise ValueError("features contain NaN or infinite values")
  y = df["label_id"].to_numpy(dtype=np.int64)
  split_of_row = df["session_id"].map(session_to_split).to_numpy()
  sessions = df["session_id"].to_numpy()

  out = {}
  for name in SPLIT_NAMES:
    mask = split_of_row == name
    out[name] = SplitData(X[mask], y[mask], sessions[mask])
  return out
