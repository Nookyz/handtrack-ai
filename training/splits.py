"""Train/validation/test split BY SESSION (never by random rows).

Neighbouring frames of one recording are almost identical; splitting them randomly would leak
training data into the test set and inflate the metrics.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence

from training.dataset_schema import LABELS

SPLIT_NAMES = ("train", "val", "test")


def split_sessions(
    sessions: Sequence[str],
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 42,
    val_sessions: Collection[str] | None = None,
    test_sessions: Collection[str] | None = None,
) -> dict[str, list[str]]:
    """Assign whole sessions to train/val/test. Deterministic for a given seed and session list.

    Pass both `val_sessions` and `test_sessions` to choose the split by hand; the remaining sessions become train.
    """
    unique = sorted(set(sessions))
    if len(unique) < 3:
        raise ValueError(f"need at least 3 sessions for a train/val/test split by session, got {len(unique)}")

    if val_sessions is not None or test_sessions is not None:
        if val_sessions is None or test_sessions is None:
            raise ValueError("give both val_sessions and test_sessions, or neither")
        val, test = set(val_sessions), set(test_sessions)
        unknown = (val | test) - set(unique)
        if unknown:
            raise ValueError(f"unknown session(s): {', '.join(sorted(unknown))}")
        if val & test:
            raise ValueError(f"session(s) in both val and test: {', '.join(sorted(val & test))}")
        if not val or not test:
            raise ValueError("val_sessions and test_sessions must not be empty")
        train = [s for s in unique if s not in val | test]
        if not train:
            raise ValueError("no session left for training")
        return {"train": train, "val": sorted(val), "test": sorted(test)}

    n = len(unique)
    n_test = max(1, round(n * test_fraction))
    n_val = max(1, round(n * val_fraction))
    while n - n_test - n_val < 1:
        if n_val > 1:
            n_val -= 1
        else:
            n_test -= 1
    order = unique.copy()
    random.Random(seed).shuffle(order)
    return {"train": sorted(order[n_test + n_val :]), "val": sorted(order[n_test : n_test + n_val]), "test": sorted(order[:n_test])}


def class_coverage(split: Mapping[str, Sequence[str]], counts: Mapping[str, Mapping[str, int]]) -> dict[str, list[str]]:
    """For each split, the classes that have no samples in it."""
    missing: dict[str, list[str]] = {}
    for name in SPLIT_NAMES:
        present = {label for session in split[name] for label, n in counts.get(session, {}).items() if n > 0}
        missing[name] = [label for label in LABELS if label not in present]
    return missing
