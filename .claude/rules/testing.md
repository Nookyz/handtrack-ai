---
paths:
  - "tests/**"
  - "backend/tests/**"
---

# Tests

- Add unit tests for preprocessing, event schemas and classifier behavior.
- Mock camera and streaming dependencies in unit tests. CI runners have no camera or GPU.
- Keep hardware integration tests separate and mark them with `@pytest.mark.hardware`.
- Tests for `backend/` go in `backend/tests/`; tests for `scripts/` and `training/` go in `tests/`.
