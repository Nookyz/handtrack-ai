---
paths:
  - "backend/app/vision/**"
  - "backend/app/capture/**"
  - "scripts/*_preview.py"
---

# Capture and inference

- Do not couple the classifier to a specific camera, or the ML model to FastAPI, WebRTC or React.
- For live inference, take the newest available frame instead of processing stale ones. Never buffer frames without a bound.
- Avoid unnecessary frame copies and color conversions.
- Make frame format, dimensions, frame rate and timestamps explicit.
- Release the camera and the hand tracker on every exit path.
- Run detection on the raw frame; mirror only for display. A mirrored input swaps the `Left`/`Right` labels.
- Training and inference share `backend/app/vision/preprocessing.py`. Bump `PREPROCESSING_VERSION` when the feature definition changes: existing models
  must then be retrained.
