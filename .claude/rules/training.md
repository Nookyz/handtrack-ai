---
paths:
  - "training/**"
  - "dataset/**"
  - "backend/app/vision/preprocessing.py"
  - "backend/app/vision/classifier.py"
  - "backend/app/vision/mlp.py"
---

# Dataset and training

Details: `docs/dataset.md` (format, collection) and `docs/training.md` (commands, known limitations).

- Keep preprocessing identical between training and inference: reuse `backend/app/vision/preprocessing.py`, never reimplement it.
- Split by recording session or person, never by random rows: neighbouring frames are nearly identical and leak into the test set.
- Do not use the test split for training, model selection or threshold tuning.
- Persist the class-label mapping with the model artifact.
- Keep random seeds configurable.
- Report per-class metrics, not accuracy alone.
- Do not claim a model is robust without testing different lighting, backgrounds, hand sizes and users.
- `training/dataset_schema.py` is the source of truth for columns and labels. Update `docs/dataset.md` when it changes.
