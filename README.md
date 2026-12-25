# GestureVision

Real-time hand gesture recognition with low-latency video streaming and a browser dashboard.
See `docs/roadmap.md` for the roadmap and `docs/architecture.md` for the target design. **Current status: Phase 3 (GStreamer and codec experiments).**

## Setup (Windows 10/11)

### 1. Python 3.10–3.12
Install from python.org (tick "Add python.exe to PATH"). Python 3.13 is not supported yet by some wheels.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[ml,dev]"
```
If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### 2. PyTorch
Choose the build at https://pytorch.org/get-started/locally/ (Windows, Pip, CPU or CUDA).
CPU example:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
CUDA is optional: a small MLP on landmarks trains fine on CPU.

### 3. GStreamer
Download **both** MSVC 64-bit installers (runtime + development) from https://gstreamer.freedesktop.org/download/,
choose the **Complete** feature set, then add this to the user PATH and open a new terminal:
```
C:\gstreamer\1.0\msvc_x86_64\bin
```
Verify:
```powershell
gst-launch-1.0 --version
gst-inspect-1.0 mfvideosrc
gst-inspect-1.0 x264enc
```
Windows camera sources are `mfvideosrc` (Media Foundation) and `ksvideosrc`; `v4l2src` is Linux-only.
For NVENC (`nvh264enc`, `nvh265enc`) you need an NVIDIA GPU, a recent driver, and the `nvcodec` plugin;
this is optional and is evaluated in Phase 3 only after a software baseline exists.

### 4. Camera
Windows Settings → Privacy & security → Camera: allow desktop apps. Close Teams/Zoom/browser tabs using the camera.

## Run

```powershell
python scripts/check_environment.py                 # full check
python scripts/check_environment.py --write-report  # also saves docs/environment-report.md
python scripts/webcam_preview.py                    # preview, q/Esc to quit
python scripts/webcam_preview.py --backend msmf --width 1280 --height 720
pytest -m "not hardware"
```

## Notes
- The preview shows *measured* FPS, which may differ from the requested value (the C310 often drops FPS in low light).
- `dataset/raw`, `dataset/processed`, and `models/` contents are git-ignored.
- `docs/environment-report.md` is git-ignored because it contains machine details; copy the needed
  versions into `docs/` manually when documenting benchmarks.
