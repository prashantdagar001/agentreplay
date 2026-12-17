# ⏪ Agent Replay

**Record, replay and branch AI agent runs locally, then turn failures into tests.**

[![CI](https://github.com/prashantdagar001/agentreplay/actions/workflows/ci.yml/badge.svg)](https://github.com/prashantdagar001/agentreplay/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An AI agent fails once in twenty runs. You try again and it works, because the model said
something slightly different. The bug is real, but you can't reproduce it.

Agent Replay records every LLM call and tool call your agent makes. Later you can:

- **Replay** a run exactly: the same code runs again, but every LLM and tool call returns
  what it returned the first time. No network calls, no API keys, no cost, same bug.
- **Branch** from any step: keep steps 1–4 from the recording, then run live from step 5 with
  a new prompt, a different model, or a tool result you choose.
- **Diff** two runs and see the first step where they went different ways.
- **Turn a failed run into a pytest test** with one command, so a fixed bug stays fixed.

Everything stays on your machine, in one SQLite file. No account, no server.

## Install

Not on PyPI yet; install from source:

```bash
git clone https://github.com/prashantdagar001/agentreplay
cd agentreplay
pip install -e ".[ui]"     # core + CLI + local web UI
pip install -e ".[dev]"    # everything, plus test and lint tools
```

## Quickstart

Add three things to your agent: wrap the LLM client, decorate your tools, and put the run
inside `record()`.

```python
import agentreplay as ar
from anthropic import Anthropic

client = ar.wrap_anthropic(Anthropic())  # or ar.wrap_openai(OpenAI())


@ar.trace_tool
def lookup_order(order_id: str) -> dict: ...


with ar.record("support-agent"):
    run_agent(client, "Where is my order A-1042?")
```

Run your program as usual. Each run is saved to `.agentreplay/traces.db`. Then:

```bash
agentreplay list                       # recorded runs
agentreplay show last                  # step-by-step timeline
agentreplay replay last                # re-run with recorded responses
agentreplay branch last --from-step 3 --model claude-sonnet-5-5
agentreplay diff <run-a> <run-b>       # where did they diverge?
agentreplay make-test last             # pytest regression test
agentreplay ui                         # web UI at http://127.0.0.1:8765
```

## Demo: from "can't reproduce" to a regression test

The repo includes a small support agent ([examples/support_agent.py](examples/support_agent.py))
that runs offline against a fake model. Like a real model, the fake one sometimes wraps its
JSON in friendly chatter, and the agent's parser crashes on it.

**1. Record the crash.** `--chatty` makes the fake model chatty every time, so the demo
always fails:

```text
$ python examples/support_agent.py --chatty "Where is my order A-1042?"
[run 3f9c1a7e2b40]
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```

**2. Look at what happened.**

```text
$ agentreplay show last
support-agent  3f9c1a7e2b40  error
recorded 5s ago · took 0.31s
JSONDecodeError: Expecting value: line 1 column 1 (char 0)

 #  kind  name                       time  tokens  result
 1  llm   anthropic.messages.create  301ms  52/24  Sure! Here's what I'll do: ```json {"tool": …
```

**3. Replay it.** The program runs again, but the LLM call returns the recorded response, so
the crash comes back every time, with no API call:

```text
$ agentreplay replay last
Reproduced run 3f9c1a7e2b40: 1 steps replayed, 0 API calls made.
```

**4. Turn it into a test, fix the bug, and watch the test pass.**

```text
$ agentreplay make-test last
Wrote tests/test_agentreplay_support_agent_3f9c1a7e2b40.py

$ pytest tests/test_agentreplay_support_agent_3f9c1a7e2b40.py    # fails: bug reproduced
# ... fix parse_action() to pull the JSON out of the reply ...
$ pytest tests/test_agentreplay_support_agent_3f9c1a7e2b40.py    # passes
```

The test and its JSON fixture can be committed. They run in CI with no API keys.

Why does the fixed code pass when the recording stops at the crash? Regression tests replay
in *stop-at-end* mode: once the fixed agent gets past the last recorded step, the replay ends
there cleanly instead of making live calls. Passing means "every response that used to break
the agent is now handled".

**5. Try a different path.** Take a successful run and re-run only its last step with another
model. Steps 1–2 come from the recording (free); step 3 runs live:

```text
$ agentreplay branch 82bdf34eb048 --from-step 3 --model fake-model-2
New run 97e32bbe3acc (ok). Compare: agentreplay diff 82bdf34eb048 97e32bbe3acc

#  A                              B                              status
1  llm anthropic.messages.create  llm anthropic.messages.create  same
2  tool lookup_order              tool lookup_order              same
3  llm anthropic.messages.create  llm anthropic.messages.create  inputs + output differ ◀ first divergence
```

`--set N=JSON` (or `N=@file.json`) makes step N return a value you choose instead of running,
which is handy for testing how the agent copes with an odd tool result or model reply.

## Python API

```python
import agentreplay as ar

# Replay in-process (handy in tests and notebooks)
with ar.replay("last") as session:
    run_agent(client, "Where is my order A-1042?")
print(session.report.describe())

# Branch: replay steps before 3, run live from step 3 with another model
with ar.branch("3f9c1a7e2b40", from_step=3, model="claude-sonnet-5-5") as session:
    run_agent(client, "Where is my order A-1042?")
print("new run:", session.run_id)

# Force a step's result (or make it raise) in a branch
with ar.branch("last", from_step=2, overrides={2: ConnectionError("search is down")}):
    ...

# Non-deterministic values that should replay identically
created = ar.now()  # time.time(), recorded
request_id = ar.uuid4()  # uuid.uuid4(), recorded
value = ar.capture("read-config", read_config, "settings.yaml")

# Costs: set your own prices (USD per million tokens)
ar.set_pricing("claude-opus-5-5", input_per_million=4.0, output_per_million=20.0)

# Extra secrets to mask before anything is written to disk
ar.add_redaction_pattern(r"ACME-\d{6}")
ar.add_redaction_key("customer_ssn")
```

## How it works

Every traced call goes through one function that, depending on the mode, either runs the
call and saves it (**record**), returns the saved result instead (**replay**), or replays up
to a step and then runs live (**branch**).

Replay matches each call to the recording by its order, kind, name and a hash of its inputs.
If your code makes a different call than the recording expects, replay stops with a
`ReplayMismatchError` that shows a diff of the inputs. That error is the point: it tells you
exactly where your run stopped matching the recording. Use `--loose` to match by name only,
for example after editing a prompt.

The CLI replays a program by starting it again with `AGENTREPLAY_MODE=replay` set; your
`record()` block picks that up. Your code does not change between recording and replaying.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design decisions and trade-offs.

## What gets stored

For each step: the kind (`llm`, `tool` or `capture`), name, inputs, output or exception,
start time, latency, model, token counts, cost, and the number of the step it ran inside.
Secrets (API keys, bearer tokens, `password`/`api_key`/`authorization` fields and more) are
masked before writing. Set `AGENTREPLAY_DB` or pass `--db` to use another database file.

## Limitations

- **Streaming LLM calls** (`stream=True`) are passed through but not recorded yet, so a run
  that streams cannot be replayed.
- **Threads:** calls from worker threads are recorded, but if several threads call tools at
  the same time, their order may differ on replay. Use loose matching, or keep traced calls
  in one thread.
- **Side effects inside tools** do not happen on replay, because tool bodies do not run.
  That is usually what you want (no duplicate emails or payments), but code that depends on
  those side effects outside the traced call will see a difference.
- Wrappers cover `messages.create` (Anthropic) and `chat.completions.create` /
  `responses.create` (OpenAI). Anything else can be traced with `@ar.trace_tool` or
  `ar.capture`.

## Development

```bash
pip install -e ".[dev]"
pytest                 # tests run offline
ruff check . && ruff format --check .
mypy
python benchmarks/overhead.py
```

## License

MIT
