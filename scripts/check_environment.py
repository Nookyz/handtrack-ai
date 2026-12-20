"""Environment check for GestureVision (Phase 0).

Uses only the standard library at import time so it still runs when
dependencies are missing. Exit code is 1 if any REQUIRED check fails.

Usage:
    python scripts/check_environment.py
    python scripts/check_environment.py --skip-camera
    python scripts/check_environment.py --write-report
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL, INFO = "OK", "WARN", "FAIL", "INFO"

# Elements Phase 3/4 will use. (name, required_for_phase0)
GST_ELEMENTS = [
    "mfvideosrc",
    "ksvideosrc",
    "videoconvert",
    "videoscale",
    "queue",
    "tee",
    "appsink",
    "appsrc",
    "x264enc",
    "x265enc",
    "h264parse",
    "h265parse",
    "rtph264pay",
    "webrtcbin",
    "nvh264enc",
    "nvh265enc",
]
# Any ONE camera source is enough on Windows.
GST_CAMERA_SOURCES = ("mfvideosrc", "ksvideosrc")


@dataclass
class Result:
    status: str
    name: str
    detail: str = ""
    hint: str = ""


def run(cmd: list[str], timeout: int = 15) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def check_system() -> list[Result]:
    res = [
        Result(
            INFO,
            "OS",
            f"{platform.system()} {platform.release()} ({platform.version()})",
        )
    ]
    res.append(Result(INFO, "Machine", platform.machine()))
    v = sys.version_info
    py = f"{v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) < (3, 15):
        res.append(Result(OK, "Python", py))
    else:
        res.append(
            Result(
                WARN,
                "Python",
                py,
                "Use Python 3.10-3.12 (MediaPipe/PyTorch wheel support).",
            )
        )
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    res.append(
        Result(
            OK if in_venv else WARN,
            "Virtualenv",
            "active" if in_venv else "not active",
            "" if in_venv else r"python -m venv .venv && .venv\Scripts\activate",
        )
    )
    return res


def check_package(import_name: str, pip_name: str, required: bool = True) -> Result:
    try:
        mod = importlib.import_module(import_name)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        return Result(
            FAIL if required else WARN,
            pip_name,
            f"import failed: {exc}",
            f"pip install {pip_name}",
        )
    return Result(OK, pip_name, str(getattr(mod, "__version__", "unknown")))


def check_python_packages() -> list[Result]:
    res = [
        check_package("numpy", "numpy"),
        check_package("cv2", "opencv-python"),
        check_package("mediapipe", "mediapipe"),
        check_package("torch", "torch"),
        check_package("pandas", "pandas", required=False),
        check_package("sklearn", "scikit-learn", required=False),
        check_package("pytest", "pytest", required=False),
    ]
    try:
        import torch

        cuda = torch.cuda.is_available()
        detail = (
            f"available, {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}"
            if cuda
            else "not available (CPU-only torch or no driver)"
        )
        res.append(
            Result(
                OK if cuda else WARN,
                "torch CUDA",
                detail,
                "" if cuda else "Optional for Phase 2. See README for the CUDA wheel.",
            )
        )
    except Exception:  # noqa: BLE001
        pass
    return res


def check_gpu() -> list[Result]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [
            Result(
                WARN,
                "NVIDIA GPU",
                "nvidia-smi not found",
                "Optional. NVENC needs an NVIDIA GPU + driver.",
            )
        ]
    code, out = run([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if code != 0 or not out:
        return [Result(WARN, "NVIDIA GPU", out or "nvidia-smi failed")]
    return [Result(OK, "NVIDIA GPU", out.splitlines()[0])]


def check_gstreamer() -> list[Result]:
    launch, inspect = shutil.which("gst-launch-1.0"), shutil.which("gst-inspect-1.0")
    if not launch or not inspect:
        return [
            Result(
                FAIL,
                "GStreamer",
                "gst-launch-1.0 / gst-inspect-1.0 not in PATH",
                r"Install the MSVC 64-bit runtime AND development installers from "
                r"gstreamer.freedesktop.org, then add C:\gstreamer\1.0\msvc_x86_64\bin to PATH.",
            )
        ]
    _, ver = run([launch, "--version"])
    res = [Result(OK, "GStreamer", ver.splitlines()[0] if ver else "unknown")]
    available = {}
    for el in GST_ELEMENTS:
        code, _ = run([inspect, el])
        available[el] = code == 0
    cam = [e for e in GST_CAMERA_SOURCES if available[e]]
    res.append(
        Result(
            OK if cam else FAIL,
            "GStreamer camera source",
            ", ".join(cam) or "none of mfvideosrc/ksvideosrc found",
            "" if cam else "Reinstall GStreamer with the 'Complete' feature set.",
        )
    )
    core_req = ["videoconvert", "videoscale", "queue", "tee", "appsink", "appsrc"]
    for el in core_req:
        res.append(
            Result(
                OK if available[el] else FAIL,
                f"gst:{el}",
                "found" if available[el] else "missing",
            )
        )
    # Needed from Phase 3/4 on: warn only.
    for el in [
        "x264enc",
        "x265enc",
        "h264parse",
        "h265parse",
        "rtph264pay",
        "webrtcbin",
    ]:
        res.append(
            Result(
                OK if available[el] else WARN,
                f"gst:{el}",
                "found" if available[el] else "missing",
                "" if available[el] else "Needed in Phase 3/4.",
            )
        )
    for el in ["nvh264enc", "nvh265enc"]:
        res.append(
            Result(
                OK if available[el] else WARN,
                f"gst:{el} (NVENC)",
                "plugin found" if available[el] else "missing",
                (
                    ""
                    if available[el]
                    else "Optional. Plugin presence does not prove NVENC works; verify in Phase 3."
                ),
            )
        )
    return res


def check_camera(max_index: int = 3) -> list[Result]:
    try:
        import cv2
    except Exception as exc:  # noqa: BLE001
        return [Result(FAIL, "Camera", f"OpenCV unavailable: {exc}")]
    backends = (
        [
            ("DSHOW", getattr(cv2, "CAP_DSHOW", None)),
            ("MSMF", getattr(cv2, "CAP_MSMF", None)),
        ]
        if platform.system() == "Windows"
        else [("ANY", cv2.CAP_ANY)]
    )
    found: list[Result] = []
    for name, api in backends:
        if api is None:
            continue
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx, api)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        h, w = frame.shape[:2]
                        found.append(
                            Result(OK, f"Camera {idx} [{name}]", f"frame {w}x{h}")
                        )
            finally:
                cap.release()
    if not found:
        return [
            Result(
                FAIL,
                "Camera",
                "no readable camera found",
                "Check USB connection, Windows Settings > Privacy > Camera, and that no other app uses it.",
            )
        ]
    return found


def render(sections: dict[str, list[Result]]) -> tuple[str, bool]:
    lines, failed = [], False
    for title, results in sections.items():
        lines.append(f"\n== {title} ==")
        for r in results:
            line = f"[{r.status:<4}] {r.name}: {r.detail}".rstrip()
            lines.append(line)
            if r.hint and r.status in (WARN, FAIL):
                lines.append(f"         -> {r.hint}")
            failed |= r.status == FAIL
    lines.append(
        "\nRESULT: "
        + (
            "FAILED - fix the [FAIL] items above."
            if failed
            else "required checks passed."
        )
    )
    return "\n".join(lines), failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--skip-camera", action="store_true", help="skip webcam probing")
    ap.add_argument(
        "--write-report",
        action="store_true",
        help="save output to docs/environment-report.md",
    )
    args = ap.parse_args(argv)

    sections = {
        "System": check_system(),
        "Python packages": check_python_packages(),
        "GPU": check_gpu(),
        "GStreamer": check_gstreamer(),
    }
    if not args.skip_camera:
        sections["Camera (OpenCV)"] = check_camera()
    text, failed = render(sections)
    print(text)
    if args.write_report:
        path = Path(__file__).resolve().parents[1] / "docs" / "environment-report.md"
        path.write_text("```text\n" + text + "\n```\n", encoding="utf-8")
        print(f"\nReport written to {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
