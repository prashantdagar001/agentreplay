from __future__ import annotations

from typing import Any

import agentreplay as ar
from agentreplay.redact import REDACTED, Redactor


def test_masks_secret_patterns_in_strings() -> None:
    r = Redactor()
    text = "key sk-ant-abcdefghijklmnop and Bearer abcdefghijklmnopqrstuvwxyz"
    out = r.redact(text)
    assert "sk-ant" not in out and "abcdefghijklmnopqrstuvwxyz" not in out
    assert out.count(REDACTED) == 2


def test_masks_sensitive_keys() -> None:
    r = Redactor()
    out = r.redact({"api_key": "plain", "headers": {"Authorization": "x"}, "query": "ok"})
    assert out == {"api_key": REDACTED, "headers": {"Authorization": REDACTED}, "query": "ok"}


def test_custom_pattern() -> None:
    r = Redactor()
    r.add_pattern(r"ACME-\d{6}")
    assert r.redact(["id ACME-123456"]) == [f"id {REDACTED}"]


def test_secrets_never_reach_the_database(store: Any) -> None:
    @ar.trace_tool
    def call_api(api_key: str, note: str) -> str:
        return f"used {api_key}"

    with ar.record("secrets") as session:
        call_api(api_key="sk-live-0123456789abcdefghij", note="hello")

    step = store.get_steps(session.run_id)[0]
    raw = repr(step.inputs) + repr(step.output)
    assert "0123456789abcdefghij" not in raw
    assert "hello" in raw
