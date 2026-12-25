# Architecture

Target architecture of GestureVision. Delivery order and acceptance criteria are in [roadmap.md](roadmap.md).

The diagram is a conceptual target, not the current state: capture, hand tracking, preprocessing, classification and smoothing exist;
the GStreamer integration, FastAPI, WebRTC, WebSocket and React parts are planned.

```text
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

## Data flows

- **Video:** camera → GStreamer → encoder → WebRTC → browser.
- **Inference:** camera/GStreamer frame → MediaPipe → normalized landmarks → PyTorch classifier → gesture event.
- **Metadata:** backend → WebSocket → React dashboard.
- **Control:** React → REST/WebSocket signaling and configuration messages → backend.

## Decisions

1. **WebRTC for video.** Video frames are never sent as Base64 over WebSocket.
2. **WebSocket for metadata and control:** gesture detections, confidence, stream state, performance metrics.
3. **Inference is independent of video transport.** The classifier is usable without a browser or GStreamer.
4. **The GStreamer pipeline is independent of the React frontend.**
5. **H.264 first for browser playback.** H.265 is tested in a separate benchmark path; not all browsers support HEVC over WebRTC.
6. **Bounded queues and a latest-frame policy for real-time inference.** Stale frames are dropped, not processed as a backlog.
7. **No hardware acceleration before a software baseline has been measured.**
8. **Timestamps and metrics are explicit.** Timestamps from unrelated clock domains are not subtracted without synchronization or a defined mapping.

## Technology stack

Use this stack unless a technical limitation is identified and documented.

| Area | Technology | Responsibility |
| --- | --- | --- |
| Main language | Python 3 | Capture, inference, backend, tooling |
| Computer vision | OpenCV | Camera access, image handling, visualization |
| Hand tracking | MediaPipe Hand Landmarker | Detect hands and extract 21 landmarks |
| ML framework | PyTorch | Train and run custom gesture classifiers |
| Data processing | NumPy, Pandas | Dataset handling and preprocessing |
| ML evaluation | scikit-learn | Splits, metrics, confusion matrix |
| Video framework | GStreamer | Capture, conversion, queues, branching, encoding |
| Video codecs | H.264 / H.265 | Codec experiments and streaming |
| Hardware encoding | NVIDIA NVENC | Optional accelerated encoding on supported systems |
| Backend | FastAPI | REST API, application lifecycle and signaling endpoints |
| Video transport | WebRTC | Low-latency browser video |
| Metadata transport | WebSocket | Gesture events, telemetry and control messages |
| Frontend | React + TypeScript | Browser dashboard |
| Charts | Recharts | Performance and analytics charts |
| Testing | pytest | Unit and integration tests |
| Packaging | Docker / Docker Compose | Optional reproducible development environment |

## Suggested repository structure

A target, not a listing of the current files. Adjust it when implementation needs become clearer; do not create empty abstractions just to match the tree.

```text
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
