"""A small customer-support agent, used to demo Agent Replay.

    python examples/support_agent.py "Where is my order A-1042?"
    python examples/support_agent.py --chatty "Where is my order A-1042?"   # always fails

It runs offline against a fake model by default. To use Claude instead, install the
``anthropic`` package, sign in (``ant auth login``) or set ANTHROPIC_API_KEY, and pass --real.

The agent has a bug on purpose: ``parse_action`` expects the model to reply with bare JSON.
When the model wraps the JSON in chatter, the agent crashes. See the README for how to
record the crash, replay it, fix it and lock the fix in with a generated test.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import agentreplay as ar

ORDERS = {
    "A-1042": {"order_id": "A-1042", "status": "shipped", "eta": "Friday"},
    "B-2077": {"order_id": "B-2077", "status": "processing", "eta": "next Tuesday"},
}

SYSTEM = (
    "You are a customer-support agent. Reply with JSON only, either "
    '{"tool": "<name>", "args": {...}} to call a tool, or {"answer": "<text>"} to reply. '
    "Tools: lookup_order(order_id), refund_policy()."
)


@ar.trace_tool
def lookup_order(order_id: str) -> dict[str, Any]:
    if order_id not in ORDERS:
        raise KeyError(f"unknown order {order_id}")
    return ORDERS[order_id]


@ar.trace_tool
def refund_policy() -> dict[str, str]:
    return {"policy": "Refunds are accepted within 30 days of delivery."}


TOOLS = {"lookup_order": lookup_order, "refund_policy": refund_policy}


def parse_action(text: str) -> dict[str, Any]:
    # BUG: models sometimes wrap the JSON in prose or a ```json fence.
    return json.loads(text)


def reply_text(response: Any) -> str:
    if getattr(response, "stop_reason", None) == "refusal":
        raise RuntimeError("The model declined to answer.")
    # Real Claude responses may contain thinking blocks before the text.
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


def run_agent(client: Any, model: str, question: str) -> str:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for _ in range(6):
        response = client.messages.create(
            model=model, max_tokens=1024, system=SYSTEM, messages=messages
        )
        text = reply_text(response)
        action = parse_action(text)
        if "answer" in action:
            return str(action["answer"])
        result = TOOLS[action["tool"]](**action.get("args", {}))
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": "Tool result: " + json.dumps(result)})
    raise RuntimeError("The agent did not finish within 6 turns.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*", default=["Where is my order A-1042?"])
    parser.add_argument("--chatty", action="store_true", help="fake model always adds chatter")
    parser.add_argument("--real", action="store_true", help="use Claude via the anthropic SDK")
    args = parser.parse_args()
    question = " ".join(args.question)

    if args.real:
        import anthropic  # type: ignore[import-not-found]

        client = anthropic.Anthropic()
        model = os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5")
    else:
        from fake_llm import FakeAnthropic

        client = FakeAnthropic(chatty=1.0 if args.chatty else 0.35)
        model = "fake-model-1"

    ar.wrap_anthropic(client)
    with ar.record("support-agent", metadata={"question": question}) as session:
        if session.run_id:
            print(f"[run {session.run_id}]", file=sys.stderr)
        print(run_agent(client, model, question))


if __name__ == "__main__":
    main()
