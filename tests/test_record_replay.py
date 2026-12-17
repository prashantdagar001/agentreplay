from __future__ import annotations

import asyncio
import contextlib
import random
import threading
from typing import Any

import pytest

import agentreplay as ar
from agentreplay.errors import ReplayMismatchError


def make_agent(client: Any) -> Any:
    @ar.trace_tool
    def lookup(order_id: str) -> dict[str, str]:
        lookup.calls += 1  # type: ignore[attr-defined]
        return {"order_id": order_id, "status": "shipped"}

    lookup.calls = 0  # type: ignore[attr-defined]

    def agent(question: str) -> str:
        first = client.messages.create(model="m", messages=[{"role": "user", "content": question}])
        info = lookup(first.content[0].text)
        second = client.messages.create(
            model="m", messages=[{"role": "user", "content": str(info)}]
        )
        return second.content[0].text

    agent.lookup = lookup  # type: ignore[attr-defined]
    return agent


def test_record_saves_steps_with_usage(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["A-1", "It shipped."]))
    agent = make_agent(client)
    with ar.record("demo", metadata={"user": "test"}) as session:
        assert agent("where?") == "It shipped."

    run = store.get_run(session.run_id)
    steps = store.get_steps(session.run_id)
    assert run.status == "ok" and run.metadata == {"user": "test"} and run.seed is not None
    assert [(s.seq, s.kind, s.name) for s in steps] == [
        (1, "llm", "anthropic.messages.create"),
        (2, "tool", "lookup"),
        (3, "llm", "anthropic.messages.create"),
    ]
    assert steps[0].input_tokens == 10 and steps[0].output_tokens == 5
    assert steps[0].model == "m"
    assert all(s.latency_ms >= 0 for s in steps)


def test_replay_reproduces_without_calling_anything(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["A-1", "It shipped."]))
    agent = make_agent(client)
    with ar.record("demo") as session:
        agent("where?")

    client2 = ar.wrap_anthropic(fake_anthropic(["something else entirely"]))
    agent2 = make_agent(client2)
    with ar.replay(session.run_id) as rs:
        assert agent2("where?") == "It shipped."

    assert client2.messages.calls == 0
    assert agent2.lookup.calls == 0
    assert rs.report is not None and rs.report.ok and rs.report.reproduced
    assert rs.report.steps_replayed == 3


def test_replay_reraises_recorded_errors(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["RAISE"]))
    with pytest.raises(TimeoutError), ar.record("flaky") as session:
        client.messages.create(model="m", messages=[])
    assert store.get_run(session.run_id).status == "error"

    client2 = ar.wrap_anthropic(fake_anthropic(["fine"]))
    with pytest.raises(TimeoutError), ar.replay(session.run_id) as rs:
        client2.messages.create(model="m", messages=[])
    assert rs.report is not None and rs.report.reproduced


def test_strict_replay_detects_changed_inputs(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["ok"]))
    with ar.record("r") as session:
        client.messages.create(model="m", messages=[{"role": "user", "content": "v1 prompt"}])

    with pytest.raises(ReplayMismatchError) as info, ar.replay(session.run_id) as rs:
        client.messages.create(model="m", messages=[{"role": "user", "content": "v2 prompt"}])
    assert info.value.seq == 1
    assert "v1 prompt" in str(info.value) and "v2 prompt" in str(info.value)
    assert rs.report is not None and rs.report.mismatch is not None

    # Loose matching only checks the call order and names.
    with ar.replay(session.run_id, strict=False) as loose:
        out = client.messages.create(model="m", messages=[{"role": "user", "content": "v2"}])
    assert out.content[0].text == "ok"
    assert loose.report is not None and loose.report.ok


def test_replay_detects_a_different_call_order(store: Any) -> None:
    @ar.trace_tool
    def a() -> int:
        return 1

    @ar.trace_tool
    def b() -> int:
        return 2

    with ar.record("r") as session:
        a()
        b()

    with (
        pytest.raises(ReplayMismatchError, match="recording has tool 'a'"),
        ar.replay(session.run_id),
    ):
        b()


def test_replay_detects_extra_calls_and_unused_steps(store: Any) -> None:
    @ar.trace_tool
    def step() -> int:
        return 1

    with ar.record("r") as session:
        step()
        step()

    with pytest.raises(ReplayMismatchError, match="no more steps"), ar.replay(session.run_id):
        step()
        step()
        step()

    with ar.replay(session.run_id) as rs:
        step()
    assert rs.report is not None and rs.report.unconsumed_steps == 1


def test_mismatch_is_reported_even_if_user_code_swallows_it(store: Any) -> None:
    @ar.trace_tool
    def tool(x: int) -> int:
        return x

    with ar.record("r") as session:
        tool(1)

    with ar.replay(session.run_id) as rs, contextlib.suppress(Exception):
        tool(2)
    assert rs.report is not None and rs.report.mismatch is not None
    assert not rs.report.ok


def test_nested_calls_are_skipped_when_parent_is_replayed(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["inner answer"]))

    @ar.trace_tool
    def research(topic: str) -> str:
        resp = client.messages.create(model="m", messages=[{"role": "user", "content": topic}])
        return "summary: " + resp.content[0].text

    @ar.trace_tool
    def finish() -> str:
        return "done"

    with ar.record("nested") as session:
        research("x")
        finish()

    steps = store.get_steps(session.run_id)
    assert [(s.seq, s.parent_seq, s.name) for s in steps] == [
        (1, None, "research"),
        (2, 1, "anthropic.messages.create"),
        (3, None, "finish"),
    ]

    with ar.replay(session.run_id) as rs:
        assert research("x") == "summary: inner answer"
        assert finish() == "done"
    assert rs.report is not None and rs.report.ok and rs.report.unconsumed_steps == 0
    assert client.messages.calls == 1  # only the original recording


def test_capture_and_random_seed_make_replay_deterministic(store: Any) -> None:
    @ar.trace_tool
    def tool(x: Any) -> Any:
        return x

    with ar.record("nondeterminism") as session:
        recorded = (ar.now(), str(ar.uuid4()), random.random())
        tool(recorded)

    with ar.replay(session.run_id) as rs:
        replayed = (ar.now(), str(ar.uuid4()), random.random())
        tool(replayed)
    assert replayed == recorded
    assert rs.report is not None and rs.report.ok


def test_async_tools_and_clients(store: Any) -> None:
    class AsyncMessages:
        calls = 0

        async def create(self, **kwargs: Any) -> dict[str, Any]:
            AsyncMessages.calls += 1
            return {"content": [{"type": "text", "text": "async hi"}], "usage": {"input_tokens": 3}}

    class AsyncClient:
        messages = AsyncMessages()

    client = ar.wrap_anthropic(AsyncClient())

    @ar.trace_tool
    async def fetch(url: str) -> str:
        await asyncio.sleep(0)
        return f"page {url}"

    async def agent() -> tuple[Any, str]:
        resp = await client.messages.create(model="m", messages=[])
        page = await fetch("http://x")
        return resp, page

    with ar.record("async") as session:
        resp, page = asyncio.run(agent())
    assert resp["content"][0]["text"] == "async hi" and page == "page http://x"
    assert store.get_steps(session.run_id)[0].input_tokens == 3

    with ar.replay(session.run_id) as rs:
        resp2, page2 = asyncio.run(agent())
    assert (resp2, page2) == (resp, page)
    assert AsyncMessages.calls == 1 and rs.report is not None and rs.report.ok


def test_calls_from_worker_threads_join_the_run(store: Any) -> None:
    @ar.trace_tool
    def work(n: int) -> int:
        return n * 2

    with ar.record("threads") as session:
        t = threading.Thread(target=work, args=(21,))
        t.start()
        t.join()
    steps = store.get_steps(session.run_id)
    assert [(s.name, s.output) for s in steps] == [("work", 42)]


def test_nested_record_joins_the_outer_run(store: Any) -> None:
    @ar.trace_tool
    def tool() -> int:
        return 1

    with ar.record("outer") as outer:
        with ar.record("inner") as inner:
            tool()
        assert inner is outer
    assert len(store.list_runs()) == 1


def test_no_session_means_no_tracing(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["plain"]))
    assert client.messages.create(model="m", messages=[]).content[0].text == "plain"
    assert store.list_runs() == []


def test_sys_exit_zero_counts_as_success(store: Any) -> None:
    with pytest.raises(SystemExit), ar.record("exit") as session:
        raise SystemExit(0)
    assert store.get_run(session.run_id).status == "ok"


def test_streaming_calls_are_not_recorded(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["x"]))
    with pytest.warns(UserWarning, match="not recorded"), ar.record("stream") as session:
        client.messages.create(model="m", messages=[], stream=True)
    assert store.get_steps(session.run_id) == []

    with pytest.raises(ar.NotReplayableError), ar.replay(session.run_id):
        client.messages.create(model="m", messages=[], stream=True)


def test_cost_uses_configured_pricing(store: Any, fake_anthropic: Any) -> None:
    from agentreplay.pricing import clear_pricing

    ar.set_pricing("fake-model", input_per_million=1.0, output_per_million=2.0)
    try:
        client = ar.wrap_anthropic(fake_anthropic(["x"]))
        with ar.record("cost") as session:
            client.messages.create(model="fake-model-2026", messages=[])
        step = store.get_steps(session.run_id)[0]
        assert step.cost_usd == pytest.approx((10 * 1.0 + 5 * 2.0) / 1_000_000)
    finally:
        clear_pricing()


def test_wrapping_twice_does_not_double_record(store: Any, fake_anthropic: Any) -> None:
    client = fake_anthropic(["x"])
    ar.wrap_anthropic(client)
    ar.wrap_anthropic(client)
    with ar.record("once") as session:
        client.messages.create(model="m", messages=[])
    assert len(store.get_steps(session.run_id)) == 1


def test_openai_shape(store: Any) -> None:
    class Completions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            }

    class Chat:
        completions = Completions()

    class Client:
        chat = Chat()

    client = ar.wrap_openai(Client())
    with ar.record("openai") as session:
        client.chat.completions.create(model="gpt-x", messages=[])
    step = store.get_steps(session.run_id)[0]
    assert step.name == "openai.chat.completions.create"
    assert (step.input_tokens, step.output_tokens) == (7, 2)


def test_stop_at_end_lets_a_fixed_program_get_past_the_crash(store: Any) -> None:
    @ar.trace_tool
    def ask() -> str:
        return "Sure! 42"

    @ar.trace_tool
    def finish(n: int) -> str:
        return f"done {n}"

    with pytest.raises(ValueError), ar.record("crash") as session:
        int(ask())  # the bug: the reply has chatter in it

    # Default replay: the fixed code makes a call that was never recorded -> mismatch.
    with pytest.raises(ReplayMismatchError), ar.replay(session.run_id):
        finish(int(ask().split()[-1]))

    # Regression-test mode: the run stops quietly at the end of the recording.
    reached_end = []
    with ar.replay(session.run_id, stop_at_end=True) as rs:
        n = int(ask().split()[-1])
        reached_end.append(n)
        finish(n)
        reached_end.append("not reached")
    assert reached_end == [42]
    assert rs.report is not None and rs.report.ok and rs.report.stopped_at_end
