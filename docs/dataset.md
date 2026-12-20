# Dataset format

Static hand gesture dataset built from MediaPipe Hand Landmarker output. **No images or video are stored**,
only landmark coordinates, which keeps recordings free of faces and backgrounds.

Source of truth for the columns: `training/dataset_schema.py`. Preprocessing: `backend/app/vision/preprocessing.py`.

## Classes

`open_palm`, `fist`, `thumbs_up`, `peace`, `pointing`, `rock` (label ids 0..5 in this order).

## Layout

```text
dataset/
├── examples/raw_example.csv     committed; 2 SYNTHETIC rows that only demonstrate the format
├── raw/<session_id>.csv         git-ignored; one file per recording session
└── processed/features.csv       git-ignored; built from raw, one row per sample
```

## Raw file (`dataset/raw/<session_id>.csv`, 134 columns)

| Columns | Meaning |
| --- | --- |
| `sample_id` | Stable id: `<session_id>-<6-digit running index>`. Indices are never reused, so gaps appear after an undo |
| `session_id` | One continuous recording, e.g. `20261220-1530-desk-lamp`. Splits are made per session |
| `timestamp_ms` | Milliseconds since the start of the recorder run (monotonic clock; restarts when a session is resumed) |
| `label` | One of the classes above |
| `handedness`, `hand_score` | `Left`/`Right` of the physical hand and the model's confidence (raw, non-mirrored frame) |
| `frame_width`, `frame_height` | Size of the frame the landmarks were detected in (needed to undo aspect distortion) |
| `lm0_x` ... `lm20_z` | 21 image landmarks: x, y normalized to the frame (0..1), z relative depth |
| `wlm0_x` ... `wlm20_z` | 21 world landmarks in meters, origin at the hand center (kept for later experiments) |

Landmark order follows MediaPipe: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky.

## Processed file (`dataset/processed/features.csv`, 67 columns)

`sample_id`, `session_id`, `label`, `label_id` and `f0` ... `f62`: the normalized feature vector.

## Preprocessing (`normalize_landmarks`)

1. Convert x, y, z to pixel units using `frame_width` and `frame_height` (avoids distortion on non-square frames).
2. Subtract the wrist, so the hand position in the image does not matter.
3. Divide by the wrist to middle finger MCP distance, so hand size and camera distance do not matter.
4. Negate x for left hands, so left hands look like right hands.

The wrist ends up at zero and the middle finger MCP has unit length. A hand where these two points coincide is rejected.

## Collecting samples

```powershell
python scripts/download_model.py                       # once
python training/collect_dataset.py --name desk-lamp    # new session, e.g. 20261220-153000-desk-lamp
python training/collect_dataset.py --session <id>      # continue an existing session
```

| Key | Action |
| --- | --- |
| `1`-`6` | Choose the gesture (recording stops) |
| `SPACE` | Start / stop recording a burst |
| `z` | Undo the last burst of this run |
| `q` / `Esc` | Quit |

- One hand is recorded per sample. A sample is saved at most every `--interval-ms` (default 100) and only if the handedness
  score is at least `--min-score` (default 0.8). Hands that cannot be normalized are skipped.
- Every sample is written and flushed immediately, so a crash loses nothing. An empty new session file is deleted on exit.
- The HUD shows `count/target` per class (`--target`, default 300). The target is a guide, not a limit.
- Start a **new session** for every change of place, lighting, camera position or person.

## Rules

- Collect across different distances, hand orientations, lighting, backgrounds and sessions.
- Split train/validation/test **by `session_id`**, never by random rows: neighbouring frames are almost identical.
- Do not commit `dataset/raw` or `dataset/processed`. Never commit recordings of other people without consent.
- Do not tune thresholds on the test split.
