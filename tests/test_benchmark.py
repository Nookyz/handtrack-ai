import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("benchmark_pipeline", Path(__file__).resolve().parents[1] / "scripts" / "benchmark_pipeline.py")
bench = importlib.util.module_from_spec(spec)
sys.modules["benchmark_pipeline"] = bench  # needed for @dataclass
spec.loader.exec_module(bench)


def _line(element: str, latency_ns: int, ts_ns: int) -> str:
  return (
    f"0:00:01.0 1 0x1 TRACE GST_TRACER :0:: element-latency, element-id=(string)0x2, element=(string){element}, "
    f"src=(string)src, time=(guint64){latency_ns}, ts=(guint64){ts_ns};\n"
  )


def test_parse_latency_log_only_reads_the_encoder():
  log = _line("enc", 2_000_000, 1_000) + _line("videoconvert0", 5, 2_000) + _line("enc", 3_000_000, 33_000_000) + "noise\n"
  assert bench.parse_latency_log(log) == [(2_000_000, 1_000), (3_000_000, 33_000_000)]


def test_throughput_from_timestamps():
  assert bench.throughput_fps([(0, 0), (0, 500_000_000), (0, 1_000_000_000)]) == pytest.approx(2.0)
  assert bench.throughput_fps([(0, 5)]) is None


def test_psnr_identical_and_different(tmp_path):
  w, h = 16, 8
  frame = np.full(w * h * 3 // 2, 100, dtype=np.uint8)
  a, b = tmp_path / "a.yuv", tmp_path / "b.yuv"
  np.concatenate([frame, frame]).tofile(a)
  np.concatenate([frame, frame]).tofile(b)
  assert bench.psnr_y(a, b, w, h) == (float("inf"), 2)
  np.concatenate([frame + 10, frame + 10]).tofile(b)
  value, frames = bench.psnr_y(a, b, w, h)
  assert frames == 2 and value == pytest.approx(10 * np.log10(255**2 / 100))


@pytest.mark.parametrize("name", list(bench.ENCODERS))
def test_encode_pipeline_contents(name, tmp_path):
  clip = bench.Clip(tmp_path / "in.yuv", 640, 480, 30)
  paced = bench.encode_pipeline(name, clip, 2500, tmp_path / "out", realtime=True)
  fast = bench.encode_pipeline(name, clip, 2500, tmp_path / "out", realtime=False)
  assert "sync=true" in paced and "sync=true" not in fast
  assert "bitrate=2500" in paced and "name=enc" in paced and name in paced
  assert f"video/x-raw,format={bench.ENCODERS[name].raw_format}" in paced
  assert not any("{" in part for part in paced)


def test_x265_bitrate_is_limited_by_vbv(tmp_path):
  clip = bench.Clip(tmp_path / "in.yuv", 640, 480, 30)
  pipeline = bench.encode_pipeline("x265enc", clip, 5000, tmp_path / "out", realtime=False)
  assert "option-string=vbv-maxrate=5000:vbv-bufsize=3000" in pipeline


def test_report_marks_missing_values():
  text = bench.format_report([{"encoder": "x264enc", "fps": None, "psnr": 40.123}], {"GPU": "n/a"}, ["nvh264enc: element not installed"])
  assert "40.12" in text and "n/a" in text and "Not measured" in text


def test_gstreamer_is_started_by_full_path(monkeypatch):
  started = []

  class FakeProcess:
    returncode = 0

    def __init__(self, argv, **kwargs) -> None:
      started.append(argv)

    def poll(self):
      return 0

  monkeypatch.setattr(bench.shutil, "which", lambda name: f"C:/gst/bin/{name}.EXE")
  monkeypatch.setattr(bench.subprocess, "Popen", FakeProcess)
  bench.run_gst(["fakesrc", "!", "fakesink"])
  assert started[0][0] == "C:/gst/bin/gst-launch-1.0.EXE"


def test_missing_gstreamer_tool_is_reported(monkeypatch):
  monkeypatch.setattr(bench.shutil, "which", lambda name: None)
  with pytest.raises(RuntimeError, match="not found in PATH"):
    bench.tool("gst-launch-1.0")
