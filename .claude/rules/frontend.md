---
paths:
  - "frontend/**"
---

# Frontend (React + TypeScript)

- Configure Prettier with `tabWidth: 2` and `printWidth: 160`, consistent with `.editorconfig`.
- Keep types synchronized with the backend event schemas.
- Handle malformed messages, disconnects and reconnects visibly.
- Do not treat the stream as healthy merely because the WebSocket is connected.
- Map landmark overlay coordinates to the displayed video size.
