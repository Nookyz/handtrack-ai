# AGENTS.md --- Real-Time Hand Gesture Recognition System

## 1. Project overview

**Project name:** GestureVision\
**Project type:** Real-Time Hand Gesture Recognition System with
low-latency video streaming and a browser dashboard.

Build a modular application that captures video from a PC webcam,
detects and tracks hands, classifies static and (later) dynamic hand
gestures using a custom-trained model, and streams live video plus
recognition metadata to a React dashboard.

The project is intended as a learning portfolio project. Prioritize
clear architecture, measurable performance, reproducibility, and
incremental delivery over premature complexity.

### Primary goals

-   Capture live video from a Logitech C310 webcam.
-   Detect hands and extract 21 hand landmarks.
-   Collect a custom dataset and train a gesture-classification model.
-   Recognize gestures in real time.
-   Build and inspect GStreamer pipelines.
-   Encode video using H.264 and H.265/HEVC and compare their
    performance.
-   Stream live video to a browser using WebRTC.
-   Send gesture events and telemetry to the browser using WebSocket.
-   Measure and optimize FPS, latency, bitrate, dropped frames, and
    resource usage.

### Non-goals for the first version

-   Training a hand-detection model from scratch.
-   Multi-camera support.
-   Cloud deployment or multi-user production infrastructure.
-   Building a general-purpose surveillance platform.
-   Making H.265 mandatory for browser playback. Browser and WebRTC HEVC
    support varies by platform.

------------------------------------------------------------------------

## 2. Technology stack

Use the following stack unless a technical limitation is identified and
documented.

  -----------------------------------------------------------------------
  Area                    Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  Main language           Python 3                Capture, inference,
                                                  backend, tooling

  Computer vision         OpenCV                  Camera access, image
                                                  handling, visualization

  Hand tracking           MediaPipe Hand          Detect hands and
                          Landmarker              extract 21 landmarks

  ML framework            PyTorch                 Train and run custom
                                                  gesture classifiers

  Data processing         NumPy, Pandas           Dataset handling and
                                                  preprocessing

  ML evaluation           scikit-learn            Splits, metrics,
                                                  confusion matrix

  Video framework         GStreamer               Capture, conversion,
                                                  queues, branching,
                                                  encoding

  Video codecs            H.264 / H.265           Codec experiments and
                                                  streaming

  Hardware encoding       NVIDIA NVENC            Optional accelerated
                                                  encoding on supported
                                                  systems

  Backend                 FastAPI                 REST API, application
                                                  lifecycle and signaling
                                                  endpoints

  Video transport         WebRTC                  Low-latency browser
                                                  video

  Metadata transport      WebSocket               Gesture events,
                                                  telemetry and control
                                                  messages

  Frontend                React + TypeScript      Browser dashboard

  Charts                  Recharts                Performance and
                                                  analytics charts

  Testing                 pytest                  Unit and integration
                                                  tests

  Packaging               Docker / Docker Compose Optional reproducible
                                                  development environment
  -----------------------------------------------------------------------

### Important architecture decisions

1.  **Use WebRTC for video.** Do not send every video frame as Base64
    over WebSocket.
2.  **Use WebSocket for metadata and control.** Examples include gesture
    detections, confidence, stream state and performance metrics.
3.  **Keep inference independent from video transport.** The classifier
    should be usable without a browser or GStreamer.
4.  **Keep the GStreamer pipeline independent from the React frontend.**
5.  **Start with H.264 for browser playback.** Test H.265 in a separate
    benchmark path; do not assume all browsers support HEVC over WebRTC.
6.  **Use bounded queues and a latest-frame policy for real-time
    inference.** Avoid processing a backlog of stale frames.
7.  **Do not add hardware acceleration until a software baseline has
    been measured.**
8.  **Keep timestamps and metrics explicit.** Do not subtract timestamps
    from unrelated clock domains without synchronization or a defined
    mapping.

------------------------------------------------------------------------

## 3. High-level architecture

``` text
                         Logitech C310
                               |
                               v
                      Camera Capture Layer
                         OpenCV / GStreamer
                               |
                               v
                         GStreamer Pipeline
                               |
                              tee
                     __________|__________
                    |                     |
                    v                     v
              AI branch              Video branch
              queue                 queue
                |                     |
             appsink              H.264 encoder
                |                     |
          OpenCV / NumPy          RTP / WebRTC
                |                     |
          MediaPipe Hands              |
                |                     |
         21 hand landmarks             |
                |                     |
        Feature preprocessing          |
                |                     |
        Custom PyTorch model           |
                |                     |
          Gesture events               |
                |                     |
                v                     v
             FastAPI backend / signaling
                    |             |
                    v             v
                WebSocket       WebRTC
                    |             |
                    +------v------+
                           |
                      React UI
```

The diagram is a conceptual target. Implement the simplest working
pipeline first; do not force every component into the first milestone.

### Main data flows

**Video flow** - Camera → GStreamer → encoder → WebRTC → browser.

**Inference flow** - Camera/GStreamer frame → MediaPipe → normalized
landmarks → PyTorch classifier → gesture event.

**Metadata flow** - Backend → WebSocket → React dashboard.

**Control flow** - React → REST/WebSocket signaling and configuration
messages → backend.

### Suggested repository structure

``` text
gesturevision/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── .gitignore
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── camera.py
│   │   │   ├── streaming.py
│   │   │   └── settings.py
│   │   ├── streaming/
│   │   │   ├── pipeline.py
│   │   │   ├── encoder.py
│   │   │   └── webrtc.py
│   │   ├── vision/
│   │   │   ├── hand_tracker.py
│   │   │   ├── preprocessing.py
│   │   │   ├── classifier.py
│   │   │   └── inference.py
│   │   ├── telemetry/
│   │   │   └── metrics.py
│   │   └── schemas/
│   │       └── events.py
│   └── tests/
├── training/
│   ├── collect_dataset.py
│   ├── validate_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── export_model.py
├── dataset/
│   ├── raw/
│   └── processed/
├── models/
│   └── .gitkeep
├── frontend/
│   ├── src/
│   └── package.json
├── scripts/
│   ├── check_environment.py
│   └── benchmark_pipeline.py
└── docs/
    ├── architecture.md
    └── benchmark-results.md
```

Adjust this structure when implementation needs become clearer. Do not
create empty abstractions just to match the tree.

------------------------------------------------------------------------

## 4. Development roadmap

Work in the order below. Each phase must produce a working, testable
result before the next phase begins.

### Phase 0 --- Environment and project skeleton

**Tasks** - Create the repository and Python virtual environment. -
Verify webcam access with OpenCV. - Install and verify GStreamer
command-line tools and required plugins. - Verify MediaPipe and PyTorch
imports. - Record OS, Python, GStreamer, OpenCV, MediaPipe, PyTorch and
GPU/driver versions. - Add a minimal README with setup and run
instructions.

**Deliverables** - Environment check script. - Webcam preview
application. - Documented development environment.

**Acceptance criteria** - Webcam frames can be captured reliably. - The
environment check reports missing dependencies clearly. - Setup steps
are reproducible.

### Phase 1 --- Hand tracking and dataset collection

**Tasks** - Capture frames from the Logitech C310. - Integrate MediaPipe
Hand Landmarker. - Draw the 21 landmarks and hand connections on the
preview. - Support no-hand and one-hand cases safely. - Extract landmark
coordinates. - Normalize coordinates to reduce sensitivity to hand
position and scale. - Build a dataset collection tool with gesture
labels. - Save samples with label, timestamp, and landmark features. -
Collect samples across different distances, orientations, lighting
conditions and sessions.

**Initial static gesture classes** - `open_palm` - `fist` -
`thumbs_up` - `peace` - `pointing` - `rock`

**Dataset guidance** - Store raw captures separately from processed
feature data. - Include a stable sample identifier and label. - Validate
missing, malformed and duplicate samples. - Split train/validation/test
by recording session or person where possible, not just by randomly
splitting near-identical frames. This reduces data leakage. - Do not
commit large raw datasets or personally identifying recordings to Git.

**Deliverables** - Live hand-tracking application. - Dataset collection
script. - Dataset schema and sample files. - Dataset validation script.

**Acceptance criteria** - Landmarks are displayed correctly when a hand
is visible. - Samples can be collected and labeled. - Invalid samples
are detected. - Dataset splits avoid placing adjacent frames from the
same recording in both training and test sets.

### Phase 2 --- Custom gesture classification

**Tasks** - Implement landmark preprocessing and normalization. -
Establish a simple baseline classifier. - Train an MLP classifier using
PyTorch. - Save model weights and class-label mapping. - Implement
real-time inference. - Add confidence scores and a configurable
confidence threshold. - Evaluate on held-out data. - Generate accuracy,
precision, recall, F1 and confusion matrix reports. - Add temporal
smoothing or a short voting window to reduce flickering predictions.

**Later extension: dynamic gestures** - Record sequences of landmarks
over time. - Define a fixed-length or padded sequence representation. -
Train an LSTM or 1D CNN. - Evaluate dynamic gestures separately from
static poses.

**Deliverables** - Training and evaluation scripts. - Versioned model
artifact. - Real-time gesture classifier. - Evaluation report.

**Acceptance criteria** - Training can be repeated from documented
commands. - The test set is not used for training or threshold tuning. -
The model predicts the defined classes in real time. - Metrics and known
failure cases are documented.

### Phase 3 --- GStreamer fundamentals and codec experiments

**Tasks** - Learn and use `gst-launch-1.0` and `gst-inspect-1.0`. -
Capture camera video with the appropriate source element for the OS. -
Explore `videoconvert`, `videoscale`, `queue`, `tee`, `appsink` and
`appsrc`. - Build a pipeline that displays or consumes camera frames. -
Build an H.264 software-encoding pipeline. - Build an H.265
software-encoding pipeline. - Check available NVIDIA encoder plugins and
test NVENC if supported. - Measure encoder throughput, CPU/GPU usage,
bitrate and latency. - Test different resolutions, frame rates and
encoder settings. - Document plugin availability and platform-specific
differences.

**Typical elements to investigate** - Camera source: `v4l2src` on Linux;
an available DirectShow or Media Foundation source on Windows. -
`videoconvert` - `videoscale` - `queue` - `tee` - `appsink` - `appsrc` -
`x264enc` - `x265enc` - `h264parse` - `h265parse` - `rtph264pay` -
`webrtcbin` - NVIDIA elements such as `nvh264enc` and `nvh265enc`, if
installed.

**Deliverables** - Reproducible GStreamer pipeline examples. -
H.264/H.265 benchmark script or procedure. - Benchmark report with
environment details.

**Acceptance criteria** - Camera video can pass through a GStreamer
pipeline. - H.264 and H.265 encoding are demonstrated where plugins are
available. - Software and hardware results are clearly distinguished. -
Results include measured values rather than assumptions.

### Phase 4 --- Streaming backend and WebRTC

**Tasks** - Create a FastAPI application. - Add health and configuration
endpoints. - Integrate GStreamer with the backend. - Build a WebRTC
video path using GStreamer `webrtcbin`. - Implement signaling: SDP
offer/answer and ICE candidate exchange. - Use WebSocket for signaling
if appropriate, and for gesture/telemetry events. - Define typed JSON
event schemas. - Add stream start/stop and error handling. - Ensure
inference stalls do not block the video branch. - Add bounded queues and
explicit backpressure/drop behavior.

**Example gesture event**

``` json
{
  "type": "gesture_detected",
  "gesture": "thumbs_up",
  "confidence": 0.97,
  "timestamp_ms": 123456789
}
```

**Example telemetry event**

``` json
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

**Deliverables** - Backend API. - WebRTC signaling and video stream. -
WebSocket event stream. - API and protocol documentation.

**Acceptance criteria** - A browser-compatible WebRTC client can receive
the live stream. - Gesture events arrive independently of video. -
Stream start/stop and failure cases are handled. - A slow inference
branch does not create an ever-growing queue of stale frames.

### Phase 5 --- React dashboard

**Tasks** - Create a React + TypeScript application. - Add a WebRTC
video player. - Connect to backend signaling. - Connect to the metadata
WebSocket. - Display the latest gesture and confidence. - Draw landmarks
as an overlay, using coordinates mapped to the displayed video. -
Display stream status and connection errors. - Add configurable stream
settings where supported by the backend. - Display FPS, bitrate, dropped
frames and latency. - Add a debug view for pipeline and WebRTC state.

**Suggested dashboard sections** - Live Video - Gesture Recognition -
Stream Configuration - Performance Monitoring - Debug / Diagnostics

**Deliverables** - Working browser dashboard. - Documented frontend
setup. - Basic UI tests for important states.

**Acceptance criteria** - Video and metadata are displayed
concurrently. - Overlay coordinates align with the video. - Disconnects
and reconnects are handled visibly. - The UI does not assume that a
stream is healthy merely because the WebSocket is connected.

### Phase 6 --- Performance optimization and long-running tests

**Tasks** - Measure capture, inference, encoding, transport and decoding
behavior. - Establish a repeatable end-to-end latency measurement
method. - Compare H.264 and H.265 in a controlled benchmark. - Compare
software and hardware encoding. - Test multiple resolutions, frame rates
and bitrates. - Tune GStreamer queue sizes and leaky behavior. - Test
inference frame skipping or latest-frame processing. - Measure CPU, GPU
and memory utilization. - Run a long-duration stability test. - Record
dropped frames, reconnects, errors and memory growth.

**Metrics** - Capture FPS - Inference FPS - Stream FPS - End-to-end
latency - Inference time - Encoding time - Decoding time, where
measurable - Bitrate - Dropped frames - CPU and GPU utilization - Memory
usage - Connection/reconnection behavior

**Deliverables** - Benchmark report. - Documented optimization
decisions. - Long-running test results. - Updated architecture
documentation.

**Acceptance criteria** - Every reported metric has a documented
measurement method. - Comparisons use the same test conditions. -
Optimizations are supported by before/after measurements. - The
application can run for an agreed test duration without uncontrolled
memory or queue growth.

------------------------------------------------------------------------

## 5. Engineering guidelines for AI coding agents

Any AI coding agent working in this repository must follow these rules.

### General workflow

-   Read this file and the README before making changes.
-   Inspect the existing code before proposing or creating new files.
-   Implement one roadmap phase or small task at a time.
-   Do not implement the entire roadmap in one change.
-   State assumptions when requirements are unclear; ask only when a
    decision blocks progress.
-   Prefer small, testable changes over large rewrites.
-   After changes, run relevant tests and report the exact commands and
    results.
-   Update documentation when behavior, setup, architecture or commands
    change.

### Architecture

-   Keep camera capture, hand tracking, feature preprocessing,
    classification, streaming and API concerns separated.
-   Define clear interfaces between modules.
-   Avoid circular dependencies.
-   Do not couple the ML model to FastAPI, WebRTC or React.
-   Do not couple the classifier to a specific camera.
-   Make hardware-dependent features optional and detect their
    availability at runtime.

### Real-time processing

-   Prefer bounded queues.
-   Avoid unbounded buffering of video frames.
-   For live inference, prefer the newest available frame over
    processing stale frames.
-   Keep expensive work off the event loop.
-   Avoid unnecessary frame copies and color conversions.
-   Make frame format, dimensions, frame rate and timestamps explicit.
-   Add graceful shutdown for camera, GStreamer and WebSocket resources.

### Machine learning

-   Keep preprocessing identical between training and inference.
-   Persist class-label mappings with model artifacts.
-   Make random seeds configurable.
-   Prevent data leakage between train, validation and test sets.
-   Report per-class metrics, not accuracy alone.
-   Do not claim a model is robust without testing different lighting,
    backgrounds, hand sizes and users.
-   Keep model artifacts and large datasets out of Git unless explicitly
    required.

### GStreamer and codecs

-   Check plugin availability with `gst-inspect-1.0` rather than
    assuming an element exists.
-   Keep pipeline strings and element configuration easy to inspect.
-   Handle bus errors, warnings and end-of-stream messages.
-   Document platform-specific elements and installation requirements.
-   Do not assume H.265 is supported by every browser or WebRTC stack.
-   Do not claim hardware acceleration is active without verifying the
    selected encoder and runtime behavior.

### API and frontend

-   Use explicit JSON schemas for WebSocket events.
-   Include event types and timestamps.
-   Handle malformed messages and disconnects.
-   Do not send raw video frames through the metadata WebSocket.
-   Keep secrets and local machine paths out of committed configuration.
-   Keep frontend types synchronized with backend event schemas.

### Code quality and testing

-   Use type hints for Python public interfaces.
-   Use clear names and small functions.
-   Add unit tests for preprocessing, event schemas and classifier
    behavior.
-   Mock camera and streaming dependencies in unit tests.
-   Keep hardware integration tests separate and mark them
    appropriately.
-   Format and lint code as described in "Code style and formatting"
    below.
-   Never silently swallow exceptions; log useful context without
    exposing secrets.

### Code style and formatting

-   Indentation is **2 spaces** in every language (Python, TypeScript,
    C/C++, YAML, JSON, Markdown). Tabs are used only in Makefiles. This
    deliberately differs from the PEP 8 default of 4 spaces.
-   Maximum line length is **160 characters**.
-   Files use UTF-8 encoding, LF line endings and a final newline.
-   `.editorconfig` and `.clang-format` in the repository root are the
    source of truth. Do not override indentation or line length per file
    or per editor, and do not rely on editor auto-detection.
-   Python: format and lint with Ruff (`ruff format`, `ruff check`).
    `pyproject.toml` sets `indent-width = 2` and `line-length = 160`.
    Do not use Black: it does not support 2-space indentation.
-   C/C++ (if added): format with `clang-format` using the repository
    `.clang-format` (LLVM base style, attached braces, left-aligned
    pointers, case-sensitive include sorting).
-   TypeScript/React: when the frontend is created, configure Prettier
    with `tabWidth: 2` and `printWidth: 160`, and keep it consistent
    with `.editorconfig`.
-   Run the formatter and linter on the files you changed before
    finishing a task. Do not reformat unrelated files; a formatting-only
    change belongs in its own commit.
-   Keep Python naming conventional: `snake_case` for functions and
    variables, `PascalCase` for classes, `UPPER_CASE` for constants.

------------------------------------------------------------------------

## 6. Definition of done

A task is complete when: - Its behavior matches the stated
requirement. - Relevant tests pass, or any unavailable
hardware-dependent test is explicitly identified. - Errors and edge
cases are handled. - Documentation and configuration examples are
updated where needed. - No unrelated files or generated artifacts are
added. - The final report summarizes files changed, commands run, test
results and remaining limitations.

A roadmap phase is complete only when its acceptance criteria are met.

------------------------------------------------------------------------

## 7. Initial task for the coding agent

Start with **Phase 0 --- Environment and project skeleton** only.

1.  Inspect the current repository and available environment.
2.  Identify the operating system and check webcam, Python, GStreamer,
    MediaPipe, PyTorch and GPU/NVENC availability.
3.  Propose a minimal dependency setup appropriate to the detected OS.
4.  Create only the initial project skeleton, environment-check script,
    webcam preview and README.
5.  Do not start dataset collection, model training, WebRTC or frontend
    implementation yet.
6.  Run the checks that are possible and report anything that requires
    manual installation or hardware access.

Do not assume Linux-specific GStreamer elements are available on
Windows. Select the camera source and installation instructions based on
the actual development OS.

------------------------------------------------------------------------

## 8. Git commits

-   Conventional Commits: `type(scope): subject`; scope is optional for
    `docs`.
-   Types: feat, fix, docs, refactor, test, build, chore, ci, perf.
-   Scopes: backend, vision, streaming, training, frontend, scripts,
    infra.
-   Subject: English, imperative mood, lowercase, no period, up to 72
    characters.
-   One logical change per commit.
-   Body (optional): explain why, not what.
-   Never commit secrets, `.env`, large raw datasets, personally
    identifying recordings, model weights or generated files (including
    `docs/environment-report.md`). See `.gitignore`.

Examples:

``` text
feat(vision): add hand landmarker wrapper
fix(streaming): drop stale frames in the inference queue
docs: describe phase 0 setup on windows
```