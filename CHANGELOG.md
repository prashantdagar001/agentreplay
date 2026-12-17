# Changelog

## 0.1.0 (2026-12-17)

First release.

- Record LLM calls (Anthropic `messages.create`, OpenAI `chat.completions.create` and
  `responses.create`, sync and async) and tool calls (`@trace_tool`) into a local SQLite file.
- Deterministic replay with strict (inputs must match) or loose (names only) matching,
  nested-call handling, recorded exceptions, recorded random seed, `ar.now()`, `ar.uuid4()`
  and `ar.capture()`.
- Branching from any step, with `--model` to swap the model and `--set` to force a step's
  result.
- Step-by-step diff with first-divergence detection.
- `make-test`: pytest regression tests with JSON fixtures that run offline, using
  stop-at-end replay so fixed code passes.
- Secret redaction, safe deserialization, JSON export.
- CLI: `list`, `show`, `replay`, `branch`, `diff`, `make-test`, `export`, `delete`, `ui`.
- Local web UI: run list, step timeline, side-by-side diff.
