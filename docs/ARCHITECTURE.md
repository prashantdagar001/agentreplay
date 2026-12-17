# Architecture

This document explains how Agent Replay works and why it is built this way.

## The big picture

```
your agent code
   │  client.messages.create(...)        @trace_tool def search(...)      ar.now()
   ▼                                      ▼                                ▼
integrations.py (wrap_anthropic / wrap_openai)   tools.py            session.capture
   └──────────────────────────────┬───────────────────────────────────────┘
                                  ▼
                 session.execute(kind, name, inputs, call)
                                  │
                     Session.run_step  (one per call)
              ┌───────────────────┼──────────────────────┐
           record               replay                  branch
       call for real      return saved result     replay until step N,
       and save it        (never call)            then call for real
              │                   │                      │
              ▼                   ▼                      ▼
        store.py (SQLite: runs + steps)   ◀── diff.py, cli.py, ui/, testgen.py
```

Everything funnels into **one function**, `Session.run_step`. The three modes are three answers
to a single question for each call: *run it, or return what was saved?* Keeping that decision
in one place is what makes branching (replay first, then live) a small addition rather than
a separate system.

## Modules

| Module | Job |
|---|---|
| `session.py` | The engine: modes, step numbering, matching, branching, reports |
| `integrations.py` | Wraps `messages.create` / `chat.completions.create` on a client instance |
| `tools.py` | `@trace_tool` for sync and async functions |
| `serialize.py` | Python objects ⇄ JSON, safe rebuilding, fingerprints |
| `redact.py` | Masks secrets before anything is written |
| `store.py` | SQLite storage and JSON export/import |
| `diff.py` | Step-by-step comparison of two runs |
| `runner.py` | Re-runs a program in a child process with `AGENTREPLAY_*` variables |
| `testgen.py`, `testing.py` | Generated regression tests and the helper they call |
| `cli.py`, `ui/` | Command line and the local web UI |

## Key design decisions

### 1. Wrap a client instance instead of patching the SDK globally

`wrap_anthropic(client)` replaces `create` on *that client only*. The alternative (patching
`anthropic.resources.Messages.create` for the whole process) traces calls you did not ask
for, breaks when the SDK moves internals around, and is hard to undo in tests. Instance
wrapping also means neither SDK is a dependency: any object with the same shape works, which
is how the test suite runs fully offline with fake clients.

### 2. Match steps by order plus a fingerprint of the inputs

Each step gets a sequence number (the order calls *start*) and a fingerprint: a SHA-256 of
`[kind, name, inputs]` serialized as canonical JSON (sorted keys). On replay, call *n* must
match recorded step *n* by kind and name, and in strict mode by fingerprint too.

Why order and not just fingerprint lookup? The same call can legitimately happen twice with
different results (ask the model the same thing twice). Order is what makes replay exact.
Why the fingerprint? It catches the case that matters most: the code now sends a *different*
prompt than the one recorded, so the recorded answer no longer belongs to it. The mismatch
error shows a diff of the inputs, which is usually the fastest route to the bug.

Strict matching is the default because silent drift is worse than a loud error. `--loose`
(name only) exists for regression tests, where you edited a prompt on purpose.

### 3. Nested calls: record the parent, skip children on replay

An LLM call inside a tool is recorded with `parent_seq` pointing at the tool's step. On
replay the tool's body does not run (its result comes from the recording), so its children
will never be called. The cursor skips them. Without this, any tool that calls a model would
break replay.

The parent is tracked with a `ContextVar`, so it follows `async` tasks correctly.

### 4. Replay by re-running the program, not by re-running a function

The CLI replays a recorded run by starting the same command again with `AGENTREPLAY_MODE`
set. `record()` reads the environment and becomes a replay. The user's code does not change
between recording and replaying, and the CLI does not need to know what the agent's entry
point is. The child writes a JSON report to a temp file so the parent can show the result.

For tests and notebooks there is also an in-process API (`ar.replay(...)`, `ar.branch(...)`).

### 5. Branching copies the shared history, then goes live

A branch is a new run linked to its parent (`parent_run_id`, `branch_from_step`). Steps
before the branch point are served from the recording and copied into the new run with the
*same step numbers*, so `diff` can line the two runs up by number and point at the first
divergence. If the program ends before reaching the branch point, only the steps it actually
replayed are copied, so a branch that crashed early never looks complete.

`--model` rewrites the `model` argument of live LLM calls. `--set N=JSON` makes step N return a
chosen value (or raise, if you pass an exception in the Python API) without running.

### 6. Regression tests stop at the end of the recording

A run that crashed has a recording that ends at the crash. After the fix, the agent goes
further and asks for steps that were never recorded. Generated tests therefore replay in
*stop-at-end* mode: reaching the end of the recording raises `RecordingExhausted`, which
`record()` catches and treats as a clean finish. It derives from `BaseException` so an
`except Exception:` in the agent cannot swallow it. The test passes when the code handles
every recorded response without crashing, and never makes live calls.

### 7. Storage: SQLite in autocommit mode, one file

Each step is written as soon as it finishes. A crash, which is the run you most want to debug,
still leaves every step before it on disk. WAL mode keeps writes cheap and lets the UI read
while an agent is recording. Inputs and outputs are JSON text, so the file can be inspected
with any SQLite tool. Runs can be exported to a self-contained JSON file, which is what the
generated tests commit as fixtures.

### 8. Safe deserialization

SDK responses are pydantic models; storing their class path lets replay hand back the same
type (`resp.content[0].text` keeps working). But a trace file might come from someone else,
and importing a module named in a file is code execution. So `from_jsonable` only rebuilds
classes whose module is **already imported** by the running program. Anything else comes
back as an `AttrDict`, a dict that also allows attribute access.

Recorded exceptions are rebuilt the same way, using `cls.__new__` so SDK errors that need
extra constructor arguments still come back as the right type and `except RateLimitError:`
still matches.

### 9. Secrets are redacted before writing

API keys, bearer tokens, AWS/GitHub/Google/Slack token formats, and any value under keys like
`api_key`, `authorization` or `password` are masked before a step reaches the database.
Fingerprints are computed on the redacted inputs so record and replay agree.

### 10. Non-determinism is captured, not ignored

`record()` picks a random seed, seeds `random`, and stores the seed; replay seeds it the same
way. `ar.now()`, `ar.uuid4()` and `ar.capture(name, fn)` record any other value that would
change between runs. Memory addresses are stripped from `repr()` fallbacks so objects without
a JSON form still fingerprint the same way on every run.

## Performance

`python benchmarks/overhead.py` on a Windows laptop (Python 3.13, ~2 KB payload):

| | per call (median) |
|---|---|
| recording overhead | ~110 µs |
| replaying a step | ~45 µs |

Against an LLM call of ~800 ms, recording adds about 0.01%.

## Known limitations

- Streaming responses are passed through but not recorded.
- Concurrent tool calls from several threads may be recorded in a different order than they
  replay; use loose matching or keep traced calls in one thread.
- Tool side effects do not happen on replay (by design).
- Only `messages.create`, `chat.completions.create` and `responses.create` are wrapped;
  anything else can be traced with `@trace_tool` or `ar.capture`.
