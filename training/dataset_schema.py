"""Dataset schema for GestureVision (Phase 1).

Raw data:       dataset/raw/<session_id>.csv      one row per sample, raw MediaPipe output, no images.
Processed data: dataset/processed/features.csv    one row per sample, normalized feature vector.
See docs/dataset.md.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from backend.app.vision.hand_tracker import NUM_LANDMARKS, HandDetection
from backend.app.vision.preprocessing import FEATURE_DIM, normalize_landmarks

LABELS: tuple[str, ...] = (
    "open_palm",
    "fist",
    "thumbs_up",
    "peace",
    "pointing",
    "rock",
)
LABEL_TO_ID: dict[str, int] = {name: i for i, name in enumerate(LABELS)}

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_META_COLUMNS = [
    "sample_id",
    "session_id",
    "timestamp_ms",
    "label",
    "handedness",
    "hand_score",
    "frame_width",
    "frame_height",
]
_AXES = ("x", "y", "z")


def _landmark_columns(prefix: str) -> list[str]:
    return [f"{prefix}{i}_{axis}" for i in range(NUM_LANDMARKS) for axis in _AXES]


def raw_columns() -> list[str]:
    """134 columns: 8 metadata + 63 image landmarks (lm*) + 63 world landmarks (wlm*)."""
    return _META_COLUMNS + _landmark_columns("lm") + _landmark_columns("wlm")


def processed_columns() -> list[str]:
    """67 columns: sample_id, session_id, label, label_id + 63 normalized features (f0..f62)."""
    return ["sample_id", "session_id", "label", "label_id"] + [
        f"f{i}" for i in range(FEATURE_DIM)
    ]


def validate_label(label: str) -> None:
    if label not in LABEL_TO_ID:
        raise ValueError(
            f"unknown label {label!r}; expected one of {', '.join(LABELS)}"
        )


def validate_session_id(session_id: str) -> None:
    """Session ids are used in file names: letters, digits, '_' and '-' only (max 64 characters)."""
    if not _SESSION_ID_RE.match(session_id):
        raise ValueError(
            f"invalid session id {session_id!r}: use letters, digits, '_' or '-' (max 64 characters)"
        )


def make_sample_id(session_id: str, index: int) -> str:
    """Stable identifier: unique within a session, reproducible from the session and row position."""
    return f"{session_id}-{index:06d}"


def _flat(values: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in np.asarray(values).reshape(-1)]


def detection_to_row(
    hand: HandDetection,
    label: str,
    session_id: str,
    sample_id: str,
    timestamp_ms: int,
    frame_size: tuple[int, int],
) -> dict[str, Any]:
    """Build one raw dataset row from a detected hand."""
    validate_label(label)
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "session_id": session_id,
        "timestamp_ms": int(timestamp_ms),
        "label": label,
        "handedness": hand.handedness,
        "hand_score": round(float(hand.score), 4),
        "frame_width": int(frame_size[0]),
        "frame_height": int(frame_size[1]),
    }
    row.update(zip(_landmark_columns("lm"), _flat(hand.landmarks)))
    row.update(zip(_landmark_columns("wlm"), _flat(hand.world_landmarks)))
    return row


def landmarks_from_row(row: Mapping[str, Any], world: bool = False) -> np.ndarray:
    """(21, 3) float32 landmarks from a raw row (image landmarks by default)."""
    cols = _landmark_columns("wlm" if world else "lm")
    return np.array([float(row[c]) for c in cols], dtype=np.float32).reshape(
        NUM_LANDMARKS, 3
    )


def feature_row(raw_row: Mapping[str, Any], mirror_left: bool = True) -> dict[str, Any]:
    """Build one processed row from a raw row, using the shared preprocessing code."""
    label = str(raw_row["label"])
    validate_label(label)
    frame_size = (int(raw_row["frame_width"]), int(raw_row["frame_height"]))
    features = normalize_landmarks(
        landmarks_from_row(raw_row), frame_size, str(raw_row["handedness"]), mirror_left
    )
    row: dict[str, Any] = {
        "sample_id": raw_row["sample_id"],
        "session_id": raw_row["session_id"],
        "label": label,
        "label_id": LABEL_TO_ID[label],
    }
    row.update({f"f{i}": round(float(v), 6) for i, v in enumerate(features)})
    return row
