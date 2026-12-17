"""Measure how much time Agent Replay adds to each traced call.

    python benchmarks/overhead.py

Each traced call is serialized, redacted, hashed and written to SQLite. We time a tool call
that does almost nothing, so the difference is almost all overhead, then compare it with a
typical LLM call latency.
"""

from __future__ import annotations

import os
import statistics
import tempfile
import time
from pathlib import Path

import agentreplay as ar

N = 2000
PAYLOAD = {
    "model": "some-model",
    "messages": [{"role": "user", "content": "Where is my order A-1042? " * 20}] * 4,
}


def plain(payload: dict) -> dict:
    return {"content": [{"type": "text", "text": "ok"}], "echo": len(str(payload))}


traced = ar.trace_tool(name="bench")(plain)


def time_calls(fn, n: int) -> list[float]:
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(PAYLOAD)
        samples.append((time.perf_counter() - t0) * 1e6)
    return samples


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["AGENTREPLAY_DB"] = str(Path(tmp) / "bench.db")
        base = time_calls(plain, N)
        with ar.record("benchmark"):
            rec = time_calls(traced, N)
        with ar.replay("last"):
            rep = time_calls(traced, N)

    base_us = statistics.median(base)
    rec_us = statistics.median(rec) - base_us
    rep_us = statistics.median(rep) - base_us
    llm_ms = 800  # a fast LLM call is usually several hundred milliseconds
    print(f"{N} calls, ~{len(str(PAYLOAD))} character payload")
    print(f"  recording overhead: {rec_us:8.1f} µs per call (median)")
    print(f"  replay time:        {rep_us:8.1f} µs per call (median)")
    print(f"  recording overhead vs a {llm_ms} ms LLM call: {rec_us / (llm_ms * 1000) * 100:.3f}%")


if __name__ == "__main__":
    main()
