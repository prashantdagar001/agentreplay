from __future__ import annotations

from typing import Any

import pytest

import agentreplay as ar
from agentreplay.diff import DIFFERENT_CALL, ONLY_A, OUTPUT_CHANGED, SAME, diff_runs


def build(client: Any) -> Any:
    @ar.trace_tool
    def search(q: str) -> list[str]:
        search.calls += 1  # type: ignore[attr-defined]
        return [f"result for {q}"]

    search.calls = 0  # type: ignore[attr-defined]

    def agent() -> str:
        plan = client.messages.create(model="small", messages=[{"role": "user", "content": "plan"}])
        found = search(plan.content[0].text)
        answer = client.messages.create(
            model="small", messages=[{"role": "user", "content": found[0]}]
        )
        return answer.content[0].text

    agent.search = search  # type: ignore[attr-defined]
    return agent


def test_branch_replays_prefix_then_runs_live(store: Any, fake_anthropic: Any) -> None:
    rec_client = ar.wrap_anthropic(fake_anthropic(["cats", "Cats are great."]))
    with ar.record("research") as original:
        build(rec_client)()

    live_client = ar.wrap_anthropic(fake_anthropic(["Better answer."]))
    agent = build(live_client)
    with ar.branch(original.run_id, from_step=3) as br:
        assert agent() == "Better answer."

    # Steps 1-2 came from the recording; only step 3 hit the "API".
    assert live_client.messages.calls == 1
    assert agent.search.calls == 0

    new_run = store.get_run(br.run_id)
    assert new_run.parent_run_id == original.run_id and new_run.branch_from_step == 3
    assert new_run.mode == "branch" and new_run.status == "ok"
    steps = store.get_steps(br.run_id)
    assert [s.seq for s in steps] == [1, 2, 3]

    result = diff_runs(store.get_steps(original.run_id), steps)
    assert [r.status for r in result.rows] == [SAME, SAME, OUTPUT_CHANGED]
    assert result.first_divergence == 3


def test_branch_with_model_override(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["cats", "answer"]))
    with ar.record("research") as original:
        build(client)()

    with ar.branch(original.run_id, from_step=3, model="big") as br:
        build(client)()

    last = store.get_steps(br.run_id)[-1]
    assert last.model == "big" and last.inputs["model"] == "big"
    assert store.get_run(br.run_id).metadata["model_override"] == "big"


def test_branch_with_overridden_tool_output(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["cats", "answer"]))
    with ar.record("research") as original:
        build(client)()

    live = ar.wrap_anthropic(fake_anthropic(["answer from override"]))
    agent = build(live)
    with ar.branch(original.run_id, from_step=2, overrides={2: ["forced result"]}) as br:
        agent()

    steps = store.get_steps(br.run_id)
    assert steps[1].output == ["forced result"] and steps[1].meta == {"overridden": True}
    assert agent.search.calls == 0
    assert "forced result" in str(steps[2].inputs)


def test_branch_override_can_simulate_a_failure(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["cats", "answer"]))
    with ar.record("research") as original:
        build(client)()

    with (
        pytest.raises(ConnectionError),
        ar.branch(
            original.run_id, from_step=2, overrides={2: ConnectionError("search is down")}
        ) as br,
    ):
        build(client)()
    assert store.get_run(br.run_id).status == "error"
    assert store.get_steps(br.run_id)[1].error["message"] == "search is down"


def test_branch_past_the_end_copies_everything(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["cats", "answer"]))
    with ar.record("research") as original:
        build(client)()
    with ar.branch(original.run_id, from_step=99) as br:
        build(client)()
    assert len(store.get_steps(br.run_id)) == 3
    assert diff_runs(store.get_steps(original.run_id), store.get_steps(br.run_id)).identical


def test_diff_classifies_rows(store: Any) -> None:
    @ar.trace_tool
    def a(x: int) -> int:
        return x

    @ar.trace_tool
    def b(x: int) -> int:
        return x

    with ar.record("one") as one:
        a(1)
        a(2)
        a(3)
    with ar.record("two") as two:
        a(1)
        b(2)

    result = diff_runs(store.get_steps(one.run_id), store.get_steps(two.run_id))
    assert [r.status for r in result.rows] == [SAME, DIFFERENT_CALL, ONLY_A]
    assert result.first_divergence == 2


def test_branch_that_crashes_early_keeps_only_what_it_ran(store: Any, fake_anthropic: Any) -> None:
    client = ar.wrap_anthropic(fake_anthropic(["cats", "answer"]))
    with ar.record("research") as original:
        build(client)()

    def crashing_agent() -> None:
        client.messages.create(model="small", messages=[{"role": "user", "content": "plan"}])
        raise RuntimeError("new bug")

    with pytest.raises(RuntimeError), ar.branch(original.run_id, from_step=3) as br:
        crashing_agent()

    assert [s.seq for s in store.get_steps(br.run_id)] == [1]
    result = diff_runs(store.get_steps(original.run_id), store.get_steps(br.run_id))
    assert result.first_divergence == 2
