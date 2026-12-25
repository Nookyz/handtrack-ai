---
paths:
  - "backend/app/main.py"
  - "backend/app/api/**"
  - "backend/app/schemas/**"
  - "backend/app/telemetry/**"
---

# Backend API and events

- Define explicit JSON schemas for WebSocket events, including an event type and a timestamp.
- Do not send raw video frames through the metadata WebSocket; video goes over WebRTC.
- Handle malformed messages and disconnects.
- Keep expensive work off the event loop.
- Shut down camera, GStreamer and WebSocket resources gracefully.
- When an event schema changes, update the matching frontend types in the same change.
