---
paths:
  - "backend/app/streaming/**"
  - "scripts/benchmark_pipeline.py"
  - "docs/pipelines.md"
  - "docs/benchmark-results*.md"
---

# GStreamer, codecs and benchmarks

Working pipeline examples: `docs/pipelines.md`.

- Check plugin availability with `gst-inspect-1.0` instead of assuming that an element exists.
- Choose the camera source for the actual OS: `mfvideosrc` or `ksvideosrc` on Windows, `v4l2src` on Linux only. Document platform-specific elements and
  installation requirements.
- Keep pipeline strings and element configuration easy to inspect.
- Handle bus errors, warnings and end-of-stream messages, and shut the pipeline down cleanly.
- Use bounded queues. A slow inference branch must not block the video branch.
- Use H.264 for browser playback. Do not assume that every browser or WebRTC stack supports H.265.
- Do not claim hardware acceleration is active without verifying the selected encoder and its runtime behavior.
- Report measured values with the measurement method, under the same test conditions for every compared variant.
- Do not subtract timestamps from unrelated clock domains without a defined mapping.
