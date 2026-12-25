# Encoder benchmark

- Date: 2026-12-24 22:42
- OS: Windows 11 (10.0.26300)
- CPU: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 28 logical cores
- GPU: NVIDIA GeForce RTX 3080, 617.42
- GStreamer: GStreamer 1.28.9
- Input: camera, 640x480 @ 30 fps, 1268 frames

| encoder | type | target kbps | actual kbps | PSNR-Y dB | max FPS | latency ms (median) | latency ms (p95) | CPU % | GPU % | NVENC % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x264enc | software | 1000 | 1003.8 | 43.54 | 1014.3 | 1.6 | 4.5 | 1.2 | 7.2 | 0.0 |
| x264enc | software | 2500 | 2483.8 | 45.37 | 550.5 | 2.1 | 5.9 | 1.2 | 6.8 | 0.0 |
| x264enc | software | 5000 | 4911.5 | 48.06 | 494.4 | 2.3 | 7.2 | 1.2 | 5.7 | 0.0 |
| x265enc | software | 1000 | 1006.4 | 44.52 | 54.9 | 13.4 | 30.3 | 3.5 | 14.7 | 0.0 |
| x265enc | software | 2500 | 2506.3 | 46.24 | 43.8 | 16.0 | 36.7 | 4.7 | 3.9 | 0.0 |
| x265enc | software | 5000 | 7715.2 | 51.61 | 39.7 | 9.9 | 52.6 | 5.5 | 0.7 | 0.0 |
| nvh264enc | hardware | 1000 | 1016.9 | 44.31 | 1416.7 | 3.1 | 4.0 | 0.3 | 2.9 | 2.9 |
| nvh264enc | hardware | 2500 | 2555.1 | 46.16 | 1458.3 | 3.1 | 4.2 | 0.2 | 3.5 | 3.1 |
| nvh264enc | hardware | 5000 | 5043.4 | 49.05 | 1484.7 | 2.3 | 3.9 | 0.2 | 6.7 | 2.2 |
| nvh265enc | hardware | 1000 | 1019.4 | 44.86 | 1398.0 | 2.4 | 4.2 | 0.2 | 6.1 | 3.3 |
| nvh265enc | hardware | 2500 | 2530.1 | 46.60 | 1353.2 | 3.2 | 4.3 | 0.2 | 6.0 | 3.9 |
| nvh265enc | hardware | 5000 | 4953.1 | 48.70 | 1538.2 | 2.7 | 4.8 | 0.2 | 13.5 | 3.5 |

> **Known issue:** the x265enc rows were measured without a VBV limit, so 5000 kbps overshot to 7715 kbps. Do not compare that row with the others.
> The script now sets the limit; rerun the benchmark to replace this report.

## Method

- Same raw I420 clip for every encoder. CBR, no B-frames, low-latency settings, key frame every 2 s (see `ENCODERS`).
- Max FPS: between the first and last encoded frame of an unpaced run; includes reading and color conversion.
- Latency: GStreamer `latency(flags=element)` tracer on the encoder while the clip is played in real time.
- CPU %: CPU time of the gst-launch process / wall time / logical cores (includes start-up).
- GPU and NVENC %: `nvidia-smi` averages for the whole GPU, so other programs are included.
- Presets of x264/x265 and NVENC are not equivalent; compare quality (PSNR) together with speed.
