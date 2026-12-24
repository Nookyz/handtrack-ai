"""Classification metrics and Markdown reports (accuracy, precision, recall, F1, confusion matrix)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, labels: Sequence[str], threshold: float) -> dict[str, Any]:
  """Metrics for softmax outputs `probs` (n, n_classes).

  Precision/recall/F1 use the argmax class. Macro averages cover only classes that occur in `y_true`.
  `coverage` is the share of samples with confidence >= threshold, `accuracy_accepted` the accuracy on those.
  """
  y_true = np.asarray(y_true)
  probs = np.asarray(probs)
  n_classes = len(labels)
  if len(y_true) == 0:
    raise ValueError("cannot evaluate an empty set")
  if probs.shape != (len(y_true), n_classes):
    raise ValueError(f"probs must have shape ({len(y_true)}, {n_classes}), got {probs.shape}")

  y_pred = probs.argmax(axis=1)
  confidence = probs.max(axis=1)
  ids = list(range(n_classes))
  precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
  present = support > 0
  accepted = confidence >= threshold
  return {
    "n_samples": int(len(y_true)),
    "labels": list(labels),
    "accuracy": float((y_pred == y_true).mean()),
    "macro_precision": float(precision[present].mean()),
    "macro_recall": float(recall[present].mean()),
    "macro_f1": float(f1[present].mean()),
    "per_class": [
      {"label": labels[i], "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i in ids
    ],
    "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    "threshold": float(threshold),
    "coverage": float(accepted.mean()),
    "accuracy_accepted": float((y_pred[accepted] == y_true[accepted]).mean()) if accepted.any() else None,
  }


def format_markdown(report: dict[str, Any], title: str) -> str:
  lines = [f"# {title}", "", f"Samples: {report['n_samples']}", ""]
  lines += [
    f"- Accuracy: **{report['accuracy']:.3f}**",
    f"- Macro precision / recall / F1 (classes present in this set): {report['macro_precision']:.3f} / "
    f"{report['macro_recall']:.3f} / **{report['macro_f1']:.3f}**",
  ]
  accepted = report["accuracy_accepted"]
  lines += [
    f"- Confidence threshold {report['threshold']:.2f}: coverage {report['coverage']:.1%}, "
    f"accuracy on accepted samples {'n/a' if accepted is None else f'{accepted:.3f}'}",
    "",
    "## Per class",
    "",
    "| class | precision | recall | F1 | support |",
    "| --- | ---: | ---: | ---: | ---: |",
  ]
  for row in report["per_class"]:
    lines.append(f"| {row['label']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['support']} |")
  labels = report["labels"]
  lines += ["", "## Confusion matrix (rows: true class, columns: predicted class)", ""]
  lines.append("| true \\ predicted | " + " | ".join(labels) + " |")
  lines.append("| --- | " + " | ".join("---:" for _ in labels) + " |")
  for label, row in zip(labels, report["confusion_matrix"]):
    lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
  return "\n".join(lines) + "\n"
