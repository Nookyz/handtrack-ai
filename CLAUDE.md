@AGENTS.md

# Claude Code

- Rules in `.claude/rules/` load automatically when you work with files that match their `paths`. Before creating the first file in a new area, read the
  matching rule yourself.
- Files in `docs/` are not loaded automatically. Read the relevant one when the task needs it.
- Put new instructions in the right place: rules for every agent in `AGENTS.md`, rules for specific files in `.claude/rules/`, explanations and reference
  material in `docs/`.
