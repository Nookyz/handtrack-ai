"""Gesture MLP definition, shared by training and inference."""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn


def build_mlp(input_dim: int, hidden: Sequence[int], num_classes: int, dropout: float) -> nn.Module:
  """Fully connected network: [Linear, ReLU, Dropout] per hidden layer, then a linear classifier (logits)."""
  if input_dim < 1 or num_classes < 2:
    raise ValueError("input_dim must be >= 1 and num_classes >= 2")
  layers: list[nn.Module] = []
  size = input_dim
  for width in hidden:
    layers += [nn.Linear(size, width), nn.ReLU(), nn.Dropout(dropout)]
    size = width
  layers.append(nn.Linear(size, num_classes))
  return nn.Sequential(*layers)
