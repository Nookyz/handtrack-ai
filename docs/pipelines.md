# GStreamer pipelines (Windows)

PowerShell treats `!` as an ordinary argument. Quote caps that contain commas. Stop a pipeline with Ctrl+C.

```powershell
# Camera preview
gst-launch-1.0 mfvideosrc ! videoconvert ! autovideosink

# Show the frame rate the camera really delivers
gst-launch-1.0 mfvideosrc ! videoconvert ! fpsdisplaysink

# tee: one branch for display, one branch that only takes the newest frame (what inference needs)
gst-launch-1.0 mfvideosrc ! videoconvert ! tee name=t `
  t. ! queue ! autovideosink `
  t. ! queue max-size-buffers=1 leaky=downstream ! videoconvert ! "video/x-raw,format=BGR" ! appsink sync=false

# H.264 software encoding to a file (-e finalizes the MP4 on Ctrl+C)
gst-launch-1.0 -e mfvideosrc ! videoconvert ! x264enc tune=zerolatency speed-preset=veryfast bitrate=2500 ! h264parse ! mp4mux ! filesink location=h264.mp4

# H.265 software encoding
gst-launch-1.0 -e mfvideosrc ! videoconvert ! x265enc tune=zerolatency speed-preset=veryfast bitrate=2500 ! h265parse ! mp4mux ! filesink location=h265.mp4

# NVENC (use nvh265enc + h265parse for H.265)
gst-launch-1.0 -e mfvideosrc ! videoconvert ! "video/x-raw,format=NV12" ! nvh264enc bitrate=2500 rc-mode=cbr tune=ultra-low-latency zerolatency=true ! h264parse ! mp4mux ! filesink location=nvh264.mp4
```

`appsrc` is the opposite of `appsink` (the application pushes frames into a pipeline). It needs application code and is introduced with the backend.

## Benchmark

```powershell
pip install psutil                                     # optional: CPU load
python scripts/benchmark_pipeline.py --record          # 20 s from the camera -> benchmarks/ (git-ignored, contains video of you)
python scripts/benchmark_pipeline.py                   # writes docs/benchmark-results-480p.md
python scripts/benchmark_pipeline.py --width 1280 --height 720 --record
python scripts/benchmark_pipeline.py --width 1280 --height 720
```

Close other programs that use the GPU or CPU while measuring.
