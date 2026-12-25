# AGENTS.md

Instructions for any AI coding agent working in this repository.

## Project

GestureVision is a real-time hand gesture recognition system: webcam capture, MediaPipe hand tracking, a custom PyTorch gesture classifier, and (planned)
low-latency WebRTC streaming to a React dashboard. It is a learning portfolio project: prefer clear architecture, measurable performance, reproducibility
and incremental delivery over premature complexity.

Out of scope for the first version: training a hand detector from scratch, multiple cameras, cloud or multi-user deployment, general-purpose surveillance.

## Repository map

| Path | Contents |
| --- | --- |
| `backend/app/capture/` | Threaded camera capture (latest-frame policy) |
| `backend/app/vision/` | Hand tracking, preprocessing, classifier, smoothing, overlay |
| `training/` | Dataset collection, validation, splits, training, evaluation |
| `scripts/` | Environment check, live previews, encoder benchmark |
| `tests/`, `backend/tests/` | pytest suites |
| `dataset/`, `models/`, `benchmarks/` | Local data, mostly git-ignored |

## Commands

```powershell
pip install -e ".[ml,dev]"            # PyTorch is installed separately, see README.md
ruff format <files>                   # format the files you changed
ruff check .
python -m pytest -m "not hardware"    # no camera or GPU needed
python scripts/check_environment.py
```

## Where to look

Read these when the task touches the topic; do not load everything up front.

| Topic | File |
| --- | --- |
| Setup and running | `README.md` |
| Target architecture, design decisions, technology stack | `docs/architecture.md` |
| Phases, tasks, acceptance criteria | `docs/roadmap.md` |
| Dataset format and collection | `docs/dataset.md` |
| Training, evaluation, known limitations | `docs/training.md` |
| GStreamer pipelines and benchmarking | `docs/pipelines.md` |

Rules for specific parts of the code are in `.claude/rules/`. Each file lists the paths it applies to under `paths`. They apply to every agent: if your
tool does not load them automatically, read the matching files before editing.

## Workflow

- Inspect the existing code before proposing or creating new files.
- Implement one roadmap phase or small task at a time, in roadmap order. Do not implement the entire roadmap in one change.
- State assumptions when requirements are unclear; ask only when a decision blocks progress.
- Prefer small, testable changes over large rewrites.
- After changes, run the relevant tests and report the exact commands and results.
- Update documentation when behavior, setup, architecture or commands change.

## Architecture

- Keep camera capture, hand tracking, feature preprocessing, classification, streaming and API concerns separated.
- Define clear interfaces between modules and avoid circular dependencies.
- Make hardware-dependent features optional and detect their availability at runtime.
- Read `docs/architecture.md` before changing module boundaries, transport or codecs.

## Code style

- Indent with **2 spaces** in every language, including Python (a deliberate difference from PEP 8). Use tabs only in Makefiles.
- Maximum line length is **160 characters**. Files use UTF-8, LF line endings and a final newline.
- `.editorconfig` and `.clang-format` are the source of truth. Do not override them per file or per editor.
- Format and lint the files you changed before finishing. Do not reformat unrelated files; a formatting-only change belongs in its own commit.
- Use clear names and small functions.
- Never silently swallow exceptions; log useful context without exposing secrets.

## Git commits

- Conventional Commits: `type(scope): subject`; scope is optional for `docs`.
- Types: feat, fix, docs, refactor, test, build, chore, ci, perf.
- Scopes: backend, vision, streaming, training, frontend, scripts, infra.
- Subject: English, imperative mood, lowercase, no period, up to 72 characters.
- One logical change per commit.
- Body (optional): explain why, not what.
- Never commit secrets, `.env`, local machine paths, large raw datasets, personally identifying recordings, model weights or generated files (including
  `docs/environment-report.md`). See `.gitignore`.

```text
feat(vision): add hand landmarker wrapper
fix(streaming): drop stale frames in the inference queue
docs: describe phase 0 setup on windows
```

## Definition of done

A task is complete when:

- Its behavior matches the stated requirement.
- Relevant tests pass, or any unavailable hardware-dependent test is explicitly identified.
- Errors and edge cases are handled.
- Documentation and configuration examples are updated where needed.
- No unrelated files or generated artifacts are added.
- The final report summarizes files changed, commands run, test results and remaining limitations.

A roadmap phase is complete only when its acceptance criteria in `docs/roadmap.md` are met.
