"""Evaluate a saved model through the same classifier class that real-time inference uses.

Usage:
    python training/evaluate.py --model models/<name>                 # validation split
    python training/evaluate.py --model models/<name> --split test    # final report only
Tune hyperparameters and the threshold on val, never on test.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.vision.classifier import GestureClassifier  # noqa: E402
from training.data import load_splits  # noqa: E402
from training.metrics import evaluate_predictions, format_markdown  # noqa: E402
from training.splits import SPLIT_NAMES  # noqa: E402


def main(argv: Sequence[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--model", type=Path, required=True, help="artifact folder written by train.py")
  ap.add_argument("--split", choices=SPLIT_NAMES, default="val")
  ap.add_argument("--threshold", type=float, help="override the stored confidence threshold")
  ap.add_argument("--features", type=Path, default=ROOT / "dataset" / "processed" / "features.csv")
  ap.add_argument("--splits", type=Path, default=ROOT / "dataset" / "processed" / "splits.json")
  args = ap.parse_args(argv)

  try:
    classifier = GestureClassifier(args.model, args.threshold)
    data = load_splits(args.features, args.splits)[args.split]
    # The test sessions must not be ones this model was trained or selected on (the split may have been rebuilt).
    seen = {s for name in ("train", "val") for s in classifier.meta["data"][name]["sessions"]}
    leaked = sorted(seen & set(data.sessions.tolist())) if args.split == "test" else []
    if leaked:
      raise ValueError(f"test sessions were used to train this model: {', '.join(leaked)}. Retrain after rebuilding the split.")
    report = evaluate_predictions(data.y, classifier.predict_proba(data.X), classifier.labels, classifier.threshold)
  except (OSError, ValueError, KeyError) as exc:
    print(f"Evaluation failed: {exc}", file=sys.stderr)
    return 1

  text = format_markdown(report, f"{args.model.name}: {args.split}")
  output = args.model / f"report-{args.split}.md"
  output.write_text(text, encoding="utf-8")
  print(text)
  print(f"Saved to {output}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
