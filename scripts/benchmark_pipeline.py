"""H.264 / H.265 encoder benchmark, software vs NVENC (Phase 3). Uses gst-launch-1.0 as a subprocess.

Usage:
    python scripts/benchmark_pipeline.py --record                 # once: capture 600 camera frames as raw I420
    python scripts/benchmark_pipeline.py                          # all available encoders on that clip
    python scripts/benchmark_pipeline.py --bitrates 2500 --encoders x264enc,nvh264enc
    python scripts/benchmark_pipeline.py --synthetic              # test pattern instead of the camera

Every encoder gets the same raw clip and two runs:
  max speed  - throughput, output bitrate, PSNR (decoded luma vs source)
  real time  - per-frame encoder latency (GStreamer latency tracer), CPU and GPU load
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_LATENCY_RE = re.compile(r"element-latency,.*?element=\(string\)enc, .*?time=\(guint64\)(\d+), ts=\(guint64\)(\d+)")


@dataclass(frozen=True)
class Encoder:
  codec: str  # "h264" or "h265"
  hardware: bool
  raw_format: str
  options: str  # {kbps}, {gop} and {vbv} (buffer size in kbit) are substituted


# Comparable intent: constant bitrate, no B-frames, low latency, one key frame every 2 seconds.
# x265enc has no CBR mode: `bitrate` alone is only an average target and can overshoot, so VBV limits are set explicitly
# (600 ms buffer, the default of x264enc).
ENCODERS: dict[str, Encoder] = {
  "x264enc": Encoder("h264", False, "I420", "bitrate={kbps} speed-preset=veryfast tune=zerolatency key-int-max={gop} bframes=0"),
  "x265enc": Encoder(
    "h265", False, "I420", "bitrate={kbps} speed-preset=veryfast tune=zerolatency key-int-max={gop} option-string=vbv-maxrate={kbps}:vbv-bufsize={vbv}"
  ),
  "nvh264enc": Encoder("h264", True, "NV12", "bitrate={kbps} rc-mode=cbr preset=p4 tune=ultra-low-latency zerolatency=true gop-size={gop} bframes=0"),
  "nvh265enc": Encoder("h265", True, "NV12", "bitrate={kbps} rc-mode=cbr preset=p4 tune=ultra-low-latency zerolatency=true gop-size={gop} bframes=0"),
}


@dataclass(frozen=True)
class Clip:
  path: Path
  width: int
  height: int
  fps: int

  @property
  def frame_bytes(self) -> int:
    return self.width * self.height * 3 // 2

  @property
  def frames(self) -> int:
    return self.path.stat().st_size // self.frame_bytes


def tool(name: str) -> str:
  """Full path of a GStreamer tool. Windows does not append .exe to names containing a dot ("gst-launch-1.0")."""
  path = shutil.which(name)
  if not path:
    raise RuntimeError(f"{name} not found in PATH")
  return path


def location(path: Path) -> str:
  return f'location="{path.resolve().as_posix()}"'


def record_pipeline(source: str, clip: Clip, frames: int) -> list[str]:
  src = f"{source} num-buffers={frames}" + (" pattern=ball is-live=false" if source == "videotestsrc" else "")
  text = f"{src} ! videoconvert ! videoscale ! videorate ! video/x-raw,format=I420,width={clip.width},height={clip.height},framerate={clip.fps}/1 ! filesink"
  return [*text.split(), location(clip.path)]


def encode_pipeline(name: str, clip: Clip, kbps: int, output: Path, realtime: bool) -> list[str]:
  enc = ENCODERS[name]
  head = ["filesrc", location(clip.path), "!", "rawvideoparse", "format=i420", f"width={clip.width}", f"height={clip.height}", f"framerate={clip.fps}/1"]
  pace = ["!", "identity", "sync=true"] if realtime else []
  convert = ["!", "videoconvert", "!", f"video/x-raw,format={enc.raw_format}"]
  encoder = ["!", name, "name=enc", *enc.options.format(kbps=kbps, gop=clip.fps * 2, vbv=kbps * 6 // 10).split()]
  tail = ["!", f"{enc.codec}parse", "!", f"video/x-{enc.codec},stream-format=byte-stream", "!", "filesink", location(output)]
  return head + pace + convert + encoder + tail


def decode_pipeline(codec: str, encoded: Path, output: Path) -> list[str]:
  return [
    "filesrc",
    location(encoded),
    "!",
    f"{codec}parse",
    "!",
    "decodebin",
    "!",
    "videoconvert",
    "!",
    "video/x-raw,format=I420",
    "!",
    "filesink",
    location(output),
  ]


def parse_latency_log(text: str) -> list[tuple[int, int]]:
  """(latency_ns, timestamp_ns) for every frame that left the element named 'enc'."""
  return [(int(m.group(1)), int(m.group(2))) for m in _LATENCY_RE.finditer(text)]


def throughput_fps(records: list[tuple[int, int]]) -> float | None:
  """Frames per second between the first and last encoded frame (process start-up is excluded)."""
  if len(records) < 2 or records[-1][1] <= records[0][1]:
    return None
  return (len(records) - 1) / ((records[-1][1] - records[0][1]) / 1e9)


def psnr_y(source: Path, decoded: Path, width: int, height: int) -> tuple[float, int]:
  """Luma PSNR over all frames and the number of decoded frames."""
  frame = width * height * 3 // 2
  a = np.memmap(source, dtype=np.uint8, mode="r")
  b = np.memmap(decoded, dtype=np.uint8, mode="r")
  n_decoded = len(b) // frame
  n = min(len(a) // frame, n_decoded)
  if n == 0:
    raise ValueError("no frames to compare")
  total = 0.0
  for i in range(n):
    start = i * frame
    diff = a[start : start + width * height].astype(np.float64) - b[start : start + width * height]
    total += float(np.mean(diff * diff))
  mse = total / n
  return (float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))), n_decoded


def gpu_usage() -> tuple[float, float] | None:
  """(gpu %, encoder %) of the whole GPU, or None."""
  exe = shutil.which("nvidia-smi")
  if not exe:
    return None
  try:
    out = subprocess.run([exe, "--query-gpu=utilization.gpu,utilization.encoder", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    gpu, enc = out.stdout.splitlines()[0].split(",")
    return float(gpu), float(enc)
  except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
    return None


def run_gst(pipeline: list[str], trace_file: Path | None = None, monitor: bool = False) -> dict[str, float | None]:
  """Run gst-launch-1.0. With `monitor`, sample CPU (needs psutil) and GPU load while it runs."""
  env = dict(os.environ)
  if trace_file:
    env.update(GST_TRACERS="latency(flags=element)", GST_DEBUG="GST_TRACER:7", GST_DEBUG_NO_COLOR="1", GST_DEBUG_FILE=str(trace_file))
  with tempfile.TemporaryFile(mode="w+") as errors:
    start = time.perf_counter()
    proc = subprocess.Popen([tool("gst-launch-1.0"), "-q", *pipeline], env=env, stdout=subprocess.DEVNULL, stderr=errors)
    handle, cpu_seconds, gpu = None, None, []
    if monitor:
      try:
        import psutil

        handle = psutil.Process(proc.pid)
      except Exception:  # noqa: BLE001 - psutil missing or the process already ended
        handle = None
    try:
      while proc.poll() is None:
        if time.perf_counter() - start > 900:
          raise RuntimeError("pipeline did not finish within 900 s")
        if monitor:
          if handle:
            try:
              times = handle.cpu_times()
              cpu_seconds = times.user + times.system
            except Exception:  # noqa: BLE001 - the process just exited
              pass
          sample = gpu_usage()
          if sample:
            gpu.append(sample)
        time.sleep(0.25)
    finally:
      if proc.poll() is None:
        proc.kill()
        proc.wait()
    wall = time.perf_counter() - start
    if proc.returncode != 0:
      errors.seek(0)
      raise RuntimeError(errors.read().strip()[-600:] or f"gst-launch-1.0 exited with {proc.returncode}")
  return {
    "cpu": None if cpu_seconds is None else 100 * cpu_seconds / wall / (os.cpu_count() or 1),
    "gpu": statistics.mean(s[0] for s in gpu) if gpu else None,
    "gpu_enc": statistics.mean(s[1] for s in gpu) if gpu else None,
  }


def benchmark(name: str, clip: Clip, kbps: int, work: Path, quick: bool) -> dict[str, float | str | None]:
  enc = ENCODERS[name]
  output, decoded, trace = work / f"{name}-{kbps}.{enc.codec}", work / "decoded.yuv", work / "trace.log"
  result: dict[str, float | str | None] = {"encoder": name, "codec": enc.codec, "type": "hardware" if enc.hardware else "software", "target_kbps": kbps}
  trace.unlink(missing_ok=True)
  run_gst(encode_pipeline(name, clip, kbps, output, realtime=False), trace)
  result["fps"] = throughput_fps(parse_latency_log(trace.read_text(errors="replace")))
  result["kbps"] = output.stat().st_size * 8 / (clip.frames / clip.fps) / 1000
  run_gst(decode_pipeline(enc.codec, output, decoded))
  result["psnr"], n_decoded = psnr_y(clip.path, decoded, clip.width, clip.height)
  if n_decoded != clip.frames:
    raise RuntimeError(f"decoded {n_decoded} frames, expected {clip.frames}")

  if not quick:
    trace.unlink(missing_ok=True)
    load = run_gst(encode_pipeline(name, clip, kbps, output, realtime=True), trace, monitor=True)
    latencies = sorted(ns / 1e6 for ns, _ in parse_latency_log(trace.read_text(errors="replace")))
    if latencies:
      result["lat_median"] = statistics.median(latencies)
      result["lat_p95"] = latencies[int(0.95 * (len(latencies) - 1))]
    result.update(load)
  return result


def _fmt(value: object, digits: int = 1) -> str:
  if value is None:
    return "n/a"
  return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def format_report(results: list[dict], info: dict[str, str], skipped: list[str]) -> str:
  lines = ["# Encoder benchmark", "", *[f"- {k}: {v}" for k, v in info.items()], ""]
  columns = [
    ("encoder", "encoder"),
    ("type", "type"),
    ("target_kbps", "target kbps"),
    ("kbps", "actual kbps"),
    ("psnr", "PSNR-Y dB"),
    ("fps", "max FPS"),
    ("lat_median", "latency ms (median)"),
    ("lat_p95", "latency ms (p95)"),
    ("cpu", "CPU %"),
    ("gpu", "GPU %"),
    ("gpu_enc", "NVENC %"),
  ]
  lines.append("| " + " | ".join(title for _, title in columns) + " |")
  lines.append("|" + " --- |" * len(columns))
  for r in results:
    lines.append("| " + " | ".join(_fmt(r.get(key), 2 if key == "psnr" else 1) for key, _ in columns) + " |")
  if skipped:
    lines += ["", "## Not measured", "", *[f"- {s}" for s in skipped]]
  lines += [
    "",
    "## Method",
    "",
    "- Same raw I420 clip for every encoder. CBR (x265: average bitrate with a VBV limit), no B-frames, low-latency settings, key frame every 2 s (see `ENCODERS`).",
    "- Max FPS: between the first and last encoded frame of an unpaced run; includes reading and color conversion.",
    "- Latency: GStreamer `latency(flags=element)` tracer on the encoder while the clip is played in real time.",
    "- CPU %: CPU time of the gst-launch process / wall time / logical cores (includes start-up).",
    "- GPU and NVENC %: `nvidia-smi` averages for the whole GPU, so other programs are included.",
    "- Presets of x264/x265 and NVENC are not equivalent; compare quality (PSNR) together with speed.",
  ]
  return "\n".join(lines) + "\n"


def gst_has(element: str) -> bool:
  return subprocess.run([tool("gst-inspect-1.0"), element], capture_output=True).returncode == 0


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--fps", type=int, default=30)
  ap.add_argument("--frames", type=int, default=600)
  ap.add_argument("--record", action="store_true", help="record the input clip from the camera and exit")
  ap.add_argument("--source", default="mfvideosrc" if platform.system() == "Windows" else "v4l2src", help="camera source element")
  ap.add_argument("--synthetic", action="store_true", help="use a generated test pattern (not representative of camera video)")
  ap.add_argument("--encoders", default=",".join(ENCODERS))
  ap.add_argument("--bitrates", default="1000,2500,5000", help="kbit/s, comma separated")
  ap.add_argument("--quick", action="store_true", help="skip the real-time run (no latency/CPU/GPU)")
  ap.add_argument("--work-dir", type=Path, default=ROOT / "benchmarks")
  ap.add_argument("--report", type=Path)
  args = ap.parse_args()

  if not shutil.which("gst-launch-1.0") or not shutil.which("gst-inspect-1.0"):
    print("gst-launch-1.0 / gst-inspect-1.0 not found in PATH.", file=sys.stderr)
    return 1
  if args.width % 8 or args.height % 2:
    print("width must be a multiple of 8 and height even (raw frames without row padding).", file=sys.stderr)
    return 1
  names = [n.strip() for n in args.encoders.split(",") if n.strip()]
  unknown = [n for n in names if n not in ENCODERS]
  if unknown:
    print(f"Unknown encoder(s): {', '.join(unknown)}", file=sys.stderr)
    return 1

  args.work_dir.mkdir(parents=True, exist_ok=True)
  kind = "synthetic" if args.synthetic else "camera"
  clip = Clip(args.work_dir / f"{kind}-{args.width}x{args.height}-{args.fps}.yuv", args.width, args.height, args.fps)
  try:
    if args.record or (args.synthetic and not clip.path.exists()):
      if not args.synthetic:
        print(f"Recording {args.frames / args.fps:.0f} s. Move your hand in front of the camera.")
      run_gst(record_pipeline("videotestsrc" if args.synthetic else args.source, clip, args.frames))
      print(f"Saved {clip.frames} frames to {clip.path}")
      if args.record:
        return 0
  except (RuntimeError, OSError) as exc:
    print(f"Recording failed: {exc}", file=sys.stderr)
    return 1
  if not clip.path.exists() or clip.frames == 0:
    print(f"No input clip at {clip.path}. Run with --record (or --synthetic).", file=sys.stderr)
    return 1

  results, skipped = [], []
  for name in names:
    if not gst_has(name):
      skipped.append(f"{name}: element not installed")
      continue
    for kbps in (int(v) for v in args.bitrates.split(",")):
      print(f"{name} @ {kbps} kbit/s ...", flush=True)
      try:
        results.append(benchmark(name, clip, kbps, args.work_dir, args.quick))
      except (RuntimeError, OSError, ValueError) as exc:
        skipped.append(f"{name} @ {kbps}: {exc}")
        print(f"  failed: {exc}", file=sys.stderr)

  version = subprocess.run([tool("gst-launch-1.0"), "--version"], capture_output=True, text=True).stdout.splitlines()
  smi = shutil.which("nvidia-smi")
  gpu_name = subprocess.run([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() if smi else ""
  info = {
    "Date": time.strftime("%Y-%m-%d %H:%M"),
    "OS": f"{platform.system()} {platform.release()} ({platform.version()})",
    "CPU": f"{platform.processor()}, {os.cpu_count()} logical cores",
    "GPU": gpu_name or "n/a",
    "GStreamer": version[-2] if len(version) > 1 else (version[0] if version else "n/a"),
    "Input": f"{kind}, {clip.width}x{clip.height} @ {clip.fps} fps, {clip.frames} frames",
  }
  report = format_report(results, info, skipped)
  path = args.report or ROOT / "docs" / f"benchmark-results-{clip.height}p.md"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(report, encoding="utf-8")
  print("\n" + report + f"\nSaved to {path}")
  return 0 if results else 1


if __name__ == "__main__":
  raise SystemExit(main())
