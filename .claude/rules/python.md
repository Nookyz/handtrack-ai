---
paths:
  - "**/*.py"
  - "pyproject.toml"
---

# Python

- Format and lint with Ruff, configured in `pyproject.toml` (`indent-width = 2`, `line-length = 160`). Do not use Black: it does not support 2-space
  indentation.
- Use type hints for public interfaces.
- Use `snake_case` for functions and variables, `PascalCase` for classes, `UPPER_CASE` for constants.
