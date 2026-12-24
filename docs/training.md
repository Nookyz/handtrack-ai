# Training the gesture classifier

```powershell
python training/validate_dataset.py                         # check raw data
python training/build_dataset.py                            # features.csv + splits.json (split by session)
python training/train.py                                    # writes models/mlp-<date-time>/
python training/evaluate.py --model models/<name>           # validation report
python training/evaluate.py --model models/<name> --split test   # final report only
```

- Model: MLP 63 -> 128 -> 64 -> 6 with dropout, Adam, early stopping on validation loss. A logistic regression baseline is printed for comparison.
- Artifact: `model.pt` (weights), `meta.json` (labels, architecture, preprocessing version, seed, sessions used), `report-*.md`.
  `models/` is git-ignored.
- Tune hyperparameters and the confidence threshold on the validation split only. `--threshold` in `evaluate.py` tries other values.
- Seeds are set with `--seed`. Results can still differ slightly across machines and PyTorch versions.
- High scores from one person and few sessions do not show robustness. Record known failure cases here after testing.
