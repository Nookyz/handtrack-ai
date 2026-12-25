# Roadmap

## Primary goals

- Capture live video from a Logitech C310 webcam.
- Detect hands and extract 21 hand landmarks.
- Collect a custom dataset and train a gesture-classification model.
- Recognize gestures in real time.
- Build and inspect GStreamer pipelines.
- Encode video using H.264 and H.265/HEVC and compare their performance.
- Stream live video to a browser using WebRTC.
- Send gesture events and telemetry to the browser using WebSocket.
- Measure and optimize FPS, latency, bitrate, dropped frames, and resource usage.

## Non-goals for the first version

- Training a hand-detection model from scratch.
- Multi-camera support.
- Cloud deployment or multi-user production infrastructure.
- Building a general-purpose surveillance platform.
- Making H.265 mandatory for browser playback. Browser and WebRTC HEVC support varies by platform.

## Phases

Work in the order below. Each phase must produce a working, testable result before the next phase begins.

### Phase 0: Environment and project skeleton

**Tasks**

- Create the repository and Python virtual environment.
- Verify webcam access with OpenCV.
- Install and verify GStreamer command-line tools and required plugins.
- Verify MediaPipe and PyTorch imports.
- Record OS, Python, GStreamer, OpenCV, MediaPipe, PyTorch and GPU/driver versions.
- Add a minimal README with setup and run instructions.

**Deliverables**

- Environment check script.
- Webcam preview application.
- Documented development environment.

**Acceptance criteria**

- Webcam frames can be captured reliably.
- The environment check reports missing dependencies clearly.
- Setup steps are reproducible.

### Phase 1: Hand tracking and dataset collection

**Tasks**

- Capture frames from the Logitech C310.
- Integrate MediaPipe Hand Landmarker.
- Draw the 21 landmarks and hand connections on the preview.
- Support no-hand and one-hand cases safely.
- Extract landmark coordinates.
- Normalize coordinates to reduce sensitivity to hand position and scale.
- Build a dataset collection tool with gesture labels.
- Save samples with label, timestamp, and landmark features.
- Collect samples across different distances, orientations, lighting conditions and sessions.

**Initial static gesture classes**

- `open_palm`
- `fist`
- `thumbs_up`
- `peace`
- `pointing`
- `rock`

**Dataset guidance**

- Store raw captures separately from processed feature data.
- Include a stable sample identifier and label.
- Validate missing, malformed and duplicate samples.
- Split train/validation/test by recording session or person where possible, not just by randomly splitting near-identical frames. This reduces data leakage.
- Do not commit large raw datasets or personally identifying recordings to Git.

**Deliverables**

- Live hand-tracking application.
- Dataset collection script.
- Dataset schema and sample files.
- Dataset validation script.

**Acceptance criteria**

- Landmarks are displayed correctly when a hand is visible.
- Samples can be collected and labeled.
- Invalid samples are detected.
- Dataset splits avoid placing adjacent frames from the same recording in both training and test sets.

### Phase 2: Custom gesture classification

**Tasks**

- Implement landmark preprocessing and normalization.
- Establish a simple baseline classifier.
- Train an MLP classifier using PyTorch.
- Save model weights and class-label mapping.
- Implement real-time inference.
- Add confidence scores and a configurable confidence threshold.
- Evaluate on held-out data.
- Generate accuracy, precision, recall, F1 and confusion matrix reports.
- Add temporal smoothing or a short voting window to reduce flickering predictions.

**Later extension: dynamic gestures**

- Record sequences of landmarks over time.
- Define a fixed-length or padded sequence representation.
- Train an LSTM or 1D CNN.
- Evaluate dynamic gestures separately from static poses.

**Deliverables**

- Training and evaluation scripts.
- Versioned model artifact.
- Real-time gesture classifier.
- Evaluation report.

**Acceptance criteria**

- Training can be repeated from documented commands.
- The test set is not used for training or threshold tuning.
- The model predicts the defined classes in real time.
- Metrics and known failure cases are documented.

### Phase 3: GStreamer fundamentals and codec experiments

**Tasks**

- Learn and use `gst-launch-1.0` and `gst-inspect-1.0`.
- Capture camera video with the appropriate source element for the OS.
- Explore `videoconvert`, `videoscale`, `queue`, `tee`, `appsink` and `appsrc`.
- Build a pipeline that displays or consumes camera frames.
- Build an H.264 software-encoding pipeline.
- Build an H.265 software-encoding pipeline.
- Check available NVIDIA encoder plugins and test NVENC if supported.
- Measure encoder throughput, CPU/GPU usage, bitrate and latency.
- Test different resolutions, frame rates and encoder settings.
- Document plugin availability and platform-specific differences.

**Typical elements to investigate**

- Camera source: `v4l2src` on Linux; an available DirectShow or Media Foundation source on Windows.
- `videoconvert`
- `videoscale`
- `queue`
- `tee`
- `appsink`
- `appsrc`
- `x264enc`
- `x265enc`
- `h264parse`
- `h265parse`
- `rtph264pay`
- `webrtcbin`
- NVIDIA elements such as `nvh264enc` and `nvh265enc`, if installed.

**Deliverables**

- Reproducible GStreamer pipeline examples.
- H.264/H.265 benchmark script or procedure.
- Benchmark report with environment details.

**Acceptance criteria**

- Camera video can pass through a GStreamer pipeline.
- H.264 and H.265 encoding are demonstrated where plugins are available.
- Software and hardware results are clearly distinguished.
- Results include measured values rather than assumptions.

### Phase 4: Streaming backend and WebRTC

**Tasks**

- Create a FastAPI application.
- Add health and configuration endpoints.
- Integrate GStreamer with the backend.
- Build a WebRTC video path using GStreamer `webrtcbin`.
- Implement signaling: SDP offer/answer and ICE candidate exchange.
- Use WebSocket for signaling if appropriate, and for gesture/telemetry events.
- Define typed JSON event schemas.
- Add stream start/stop and error handling.
- Ensure inference stalls do not block the video branch.
- Add bounded queues and explicit backpressure/drop behavior.

**Example gesture event**

```json
{
  "type": "gesture_detected",
  "gesture": "thumbs_up",
  "confidence": 0.97,
  "timestamp_ms": 123456789
}
```

**Example telemetry event**

```json
{
  "type": "stream_stats",
  "capture_fps": 30,
  "inference_fps": 24,
  "stream_fps": 30,
  "bitrate_kbps": 2000,
  "codec": "H264",
  "dropped_frames": 0
}
```

Values above are examples, not performance targets.

**Deliverables**

- Backend API.
- WebRTC signaling and video stream.
- WebSocket event stream.
- API and protocol documentation.

**Acceptance criteria**

- A browser-compatible WebRTC client can receive the live stream.
- Gesture events arrive independently of video.
- Stream start/stop and failure cases are handled.
- A slow inference branch does not create an ever-growing queue of stale frames.

### Phase 5: React dashboard

**Tasks**

- Create a React + TypeScript application.
- Add a WebRTC video player.
- Connect to backend signaling.
- Connect to the metadata WebSocket.
- Display the latest gesture and confidence.
- Draw landmarks as an overlay, using coordinates mapped to the displayed video.
- Display stream status and connection errors.
- Add configurable stream settings where supported by the backend.
- Display FPS, bitrate, dropped frames and latency.
- Add a debug view for pipeline and WebRTC state.

**Suggested dashboard sections**

- Live Video
- Gesture Recognition
- Stream Configuration
- Performance Monitoring
- Debug / Diagnostics

**Deliverables**

- Working browser dashboard.
- Documented frontend setup.
- Basic UI tests for important states.

**Acceptance criteria**

- Video and metadata are displayed concurrently.
- Overlay coordinates align with the video.
- Disconnects and reconnects are handled visibly.
- The UI does not assume that a stream is healthy merely because the WebSocket is connected.

### Phase 6: Performance optimization and long-running tests

**Tasks**

- Measure capture, inference, encoding, transport and decoding behavior.
- Establish a repeatable end-to-end latency measurement method.
- Compare H.264 and H.265 in a controlled benchmark.
- Compare software and hardware encoding.
- Test multiple resolutions, frame rates and bitrates.
- Tune GStreamer queue sizes and leaky behavior.
- Test inference frame skipping or latest-frame processing.
- Measure CPU, GPU and memory utilization.
- Run a long-duration stability test.
- Record dropped frames, reconnects, errors and memory growth.

**Metrics**

- Capture FPS
- Inference FPS
- Stream FPS
- End-to-end latency
- Inference time
- Encoding time
- Decoding time, where measurable
- Bitrate
- Dropped frames
- CPU and GPU utilization
- Memory usage
- Connection/reconnection behavior

**Deliverables**

- Benchmark report.
- Documented optimization decisions.
- Long-running test results.
- Updated architecture documentation.

**Acceptance criteria**

- Every reported metric has a documented measurement method.
- Comparisons use the same test conditions.
- Optimizations are supported by before/after measurements.
- The application can run for an agreed test duration without uncontrolled memory or queue growth.
