"""Train the gesture MLP (Phase 2). Uses the train and val splits only; the test split is never read for decisions.

Usage:
    python training/build_dataset.py        # first: features.csv and splits.json
    python training/train.py
    python training/train.py --epochs 200 --hidden 128,64 --seed 7 --class-weights
Writes models/<name>/{model.pt, meta.json, report-val.md}.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from backend.app.vision.classifier import ARTIFACT_FORMAT_VERSION  # noqa: E402
from backend.app.vision.mlp import build_mlp  # noqa: E402
from backend.app.vision.preprocessing import FEATURE_DIM, PREPROCESSING_VERSION  # noqa: E402
from training.data import SplitData, load_splits  # noqa: E402
from training.dataset_schema import LABELS  # noqa: E402
from training.metrics import evaluate_predictions, format_markdown  # noqa: E402


def set_seed(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


def class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
  """Inverse-frequency weights; classes without samples get 0."""
  counts = np.bincount(y, minlength=num_classes).astype(np.float64)
  present = counts > 0
  weights = np.zeros(num_classes)
  weights[present] = counts.sum() / (present.sum() * counts[present])
  return torch.tensor(weights, dtype=torch.float32)


def fit(train: SplitData, val: SplitData, args: argparse.Namespace) -> tuple[torch.nn.Module, int, int]:
  """Train with early stopping on validation loss. Returns (best model, best epoch, epochs run)."""
  model = build_mlp(FEATURE_DIM, args.hidden, len(LABELS), args.dropout)
  optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  weight = class_weights(train.y, len(LABELS)) if args.class_weights else None
  x_train, y_train = torch.from_numpy(train.X.copy()), torch.from_numpy(train.y.copy())
  x_val, y_val = torch.from_numpy(val.X.copy()), torch.from_numpy(val.y.copy())
  generator = torch.Generator().manual_seed(args.seed)

  best_loss, best_state, best_epoch, epoch = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
  for epoch in range(1, args.epochs + 1):
    model.train()
    order = torch.randperm(len(y_train), generator=generator)
    for start in range(0, len(order), args.batch_size):
      idx = order[start : start + args.batch_size]
      batch = x_train[idx]
      if args.noise > 0:  # small jitter makes the model less sensitive to landmark noise
        batch = batch + args.noise * torch.randn(batch.shape, generator=generator)
      optimizer.zero_grad()
      F.cross_entropy(model(batch), y_train[idx], weight=weight).backward()
      optimizer.step()

    model.eval()
    with torch.no_grad():
      val_loss = F.cross_entropy(model(x_val), y_val).item()
    if val_loss < best_loss - 1e-5:
      best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
    elif epoch - best_epoch >= args.patience:
      break
    if epoch == 1 or epoch % 10 == 0:
      print(f"epoch {epoch:>4}  val_loss {val_loss:.4f}  best {best_loss:.4f} (epoch {best_epoch})")

  model.load_state_dict(best_state)
  model.eval()
  return model, best_epoch, epoch


def baseline_report(train: SplitData, val: SplitData, threshold: float) -> dict:
  """Logistic regression on the same features: the MLP should at least match it."""
  clf = LogisticRegression(max_iter=2000).fit(train.X, train.y)
  probs = np.zeros((len(val), len(LABELS)))
  probs[:, clf.classes_] = clf.predict_proba(val.X)
  return evaluate_predictions(val.y, probs, LABELS, threshold)


def _parse_hidden(text: str) -> list[int]:
  return [int(v) for v in text.split(",") if v.strip()]


def main(argv: Sequence[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--features", type=Path, default=ROOT / "dataset" / "processed" / "features.csv")
  ap.add_argument("--splits", type=Path, default=ROOT / "dataset" / "processed" / "splits.json")
  ap.add_argument("--out-dir", type=Path, default=ROOT / "models")
  ap.add_argument("--name", help="artifact folder name (default: mlp-<date-time>)")
  ap.add_argument("--hidden", type=_parse_hidden, default=[128, 64])
  ap.add_argument("--dropout", type=float, default=0.2)
  ap.add_argument("--epochs", type=int, default=150)
  ap.add_argument("--patience", type=int, default=20)
  ap.add_argument("--batch-size", type=int, default=64)
  ap.add_argument("--lr", type=float, default=1e-3)
  ap.add_argument("--weight-decay", type=float, default=1e-4)
  ap.add_argument("--noise", type=float, default=0.02, help="std of Gaussian feature noise during training (0 = off)")
  ap.add_argument("--class-weights", action="store_true", help="weight the loss by inverse class frequency")
  ap.add_argument("--threshold", type=float, default=0.7, help="default confidence threshold stored with the model")
  ap.add_argument("--seed", type=int, default=42)
  args = ap.parse_args(argv)

  try:
    splits = load_splits(args.features, args.splits)
  except (OSError, ValueError, KeyError) as exc:
    print(f"Cannot load the dataset: {exc}", file=sys.stderr)
    return 1
  train, val = splits["train"], splits["val"]
  if len(np.unique(train.y)) < 2 or len(val) == 0:
    print("Need at least 2 classes in the train split and a non-empty val split.", file=sys.stderr)
    return 1
  for name, data in (("train", train), ("val", val)):
    missing = [label for i, label in enumerate(LABELS) if i not in data.y]
    if missing:
      print(f"WARNING: {name} split has no samples for: {', '.join(missing)}")

  target = args.out_dir / (args.name or f"mlp-{datetime.now():%Y%m%d-%H%M%S}")
  if target.exists():
    print(f"{target} already exists; choose another --name.", file=sys.stderr)
    return 1

  set_seed(args.seed)
  baseline = baseline_report(train, val, args.threshold)
  model, best_epoch, epochs_run = fit(train, val, args)
  with torch.no_grad():
    probs = torch.softmax(model(torch.from_numpy(val.X.copy())), dim=1).numpy()
  report = evaluate_predictions(val.y, probs, LABELS, args.threshold)

  target.mkdir(parents=True)
  torch.save(model.state_dict(), target / "model.pt")
  meta = {
    "format_version": ARTIFACT_FORMAT_VERSION,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "labels": list(LABELS),
    "input_dim": FEATURE_DIM,
    "hidden": args.hidden,
    "dropout": args.dropout,
    "confidence_threshold": args.threshold,
    "preprocessing": {"version": PREPROCESSING_VERSION, "mirror_left": True},
    "training": {
      "seed": args.seed,
      "lr": args.lr,
      "weight_decay": args.weight_decay,
      "batch_size": args.batch_size,
      "noise": args.noise,
      "class_weights": args.class_weights,
      "best_epoch": best_epoch,
      "epochs_run": epochs_run,
    },
    "data": {name: {"samples": len(d), "sessions": sorted(set(d.sessions.tolist()))} for name, d in splits.items()},
    "val": {"accuracy": report["accuracy"], "macro_f1": report["macro_f1"], "baseline_macro_f1": baseline["macro_f1"]},
  }
  (target / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
  (target / "report-val.md").write_text(format_markdown(report, f"{target.name}: validation"), encoding="utf-8")

  print(f"\nBaseline (logistic regression) val macro F1: {baseline['macro_f1']:.3f}")
  print(f"MLP                            val macro F1: {report['macro_f1']:.3f}  (best epoch {best_epoch}/{epochs_run})")
  print(f"Saved model to {target}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
