"""A fake Anthropic-style client so the demo runs offline, with no API key and no cost.

It has the same shape as the real SDK (``client.messages.create(...)`` returning an object
with ``.content[0].text`` and ``.usage``), which is all Agent Replay's wrapper needs.

Like a real model it is a little unpredictable: about one time in three it wraps its JSON
answer in friendly chatter, which is exactly the kind of failure that is hard to reproduce
without a recording.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass
class Message:
    id: str
    model: str
    content: list[TextBlock]
    usage: Usage
    stop_reason: str = "end_turn"
    role: str = "assistant"
    type: str = "message"


@dataclass
class _Messages:
    chatty: float
    calls: int = field(default=0)

    def create(
        self, *, model: str, max_tokens: int, messages: list[dict], system: str = ""
    ) -> Message:
        self.calls += 1
        time.sleep(random.uniform(0.15, 0.4))  # pretend to be a network call
        last = messages[-1]["content"]
        if last.startswith("Tool result:"):
            result = json.loads(last[len("Tool result:") :])
            if "status" in result:
                reply = {
                    "answer": f"Your order {result['order_id']} is {result['status']} "
                    f"and should arrive by {result['eta']}."
                }
            else:
                reply = {"answer": result.get("policy", "Sorry, I could not find that.")}
        else:
            match = re.search(r"\b([A-Z]-\d{4})\b", last)
            if match:
                reply = {"tool": "lookup_order", "args": {"order_id": match.group(1)}}
            elif "refund" in last.lower():
                reply = {"tool": "refund_policy", "args": {}}
            else:
                reply = {"answer": "Could you share your order number (like A-1042)?"}

        text = json.dumps(reply)
        if random.random() < self.chatty:
            text = f"Sure! Here's what I'll do:\n```json\n{text}\n```"
        prompt_words = sum(len(str(m["content"]).split()) for m in messages) + len(system.split())
        return Message(
            id=f"msg_{random.getrandbits(48):012x}",
            model=model,
            content=[TextBlock(text)],
            usage=Usage(input_tokens=prompt_words * 2, output_tokens=len(text.split()) * 2),
        )


class FakeAnthropic:
    def __init__(self, chatty: float = 0.35) -> None:
        self.messages = _Messages(chatty)
