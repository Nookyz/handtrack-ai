import csv
from pathlib import Path

import numpy as np
import pytest

from backend.app.vision.hand_tracker import HandDetection
from backend.app.vision.preprocessing import FEATURE_DIM, normalize_landmarks
from training.dataset_schema import (
    LABEL_TO_ID,
    LABELS,
    detection_to_row,
    feature_row,
    landmarks_from_row,
    make_sample_id,
    processed_columns,
    raw_columns,
    validate_label,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "dataset" / "examples" / "raw_example.csv"


def _hand(handedness: str = "Right") -> HandDetection:
    rng = np.random.default_rng(1)
    lm = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    return HandDetection(handedness, 0.9, lm, rng.uniform(-0.1, 0.1, size=(21, 3)).astype(np.float32))


def test_column_counts_and_uniqueness():
    raw, processed = raw_columns(), processed_columns()
    assert len(raw) == 134 and len(set(raw)) == 134
    assert len(processed) == 4 + FEATURE_DIM and len(set(processed)) == len(processed)


def test_labels_match_agents_md():
    assert LABELS == ("open_palm", "fist", "thumbs_up", "peace", "pointing", "rock")
    assert [LABEL_TO_ID[n] for n in LABELS] == list(range(6))


def test_unknown_label_rejected():
    with pytest.raises(ValueError, match="unknown label"):
        validate_label("wave")
    with pytest.raises(ValueError):
        detection_to_row(_hand(), "wave", "s", "s-000000", 0, (640, 480))


def test_sample_id_is_stable():
    assert make_sample_id("sess", 7) == "sess-000007"


def test_raw_row_round_trip():
    hand = _hand()
    row = detection_to_row(hand, "fist", "sess", make_sample_id("sess", 0), 1234, (640, 480))
    assert set(row) == set(raw_columns())
    np.testing.assert_allclose(landmarks_from_row(row), hand.landmarks, atol=1e-6)
    np.testing.assert_allclose(landmarks_from_row(row, world=True), hand.world_landmarks, atol=1e-6)


def test_feature_row_uses_shared_preprocessing():
    hand = _hand("Left")
    raw = detection_to_row(hand, "peace", "sess", "sess-000001", 5, (640, 480))
    processed = feature_row(raw)
    assert list(processed) == processed_columns()
    assert processed["label_id"] == LABEL_TO_ID["peace"]
    expected = normalize_landmarks(hand.landmarks, (640, 480), "Left")
    np.testing.assert_allclose([processed[f"f{i}"] for i in range(FEATURE_DIM)], expected, atol=1e-5)


def test_example_file_matches_schema():
    with open(EXAMPLE, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == raw_columns()
    assert len(rows) == 2
    assert len({r["sample_id"] for r in rows}) == 2
    assert [feature_row(r)["label"] for r in rows] == ["open_palm", "fist"]
