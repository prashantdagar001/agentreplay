from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentreplay.store import Store


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own database and no leftover AGENTREPLAY_* settings."""
    for var in (
        "AGENTREPLAY_MODE",
        "AGENTREPLAY_RUN",
        "AGENTREPLAY_SOURCE",
        "AGENTREPLAY_STRICT",
        "AGENTREPLAY_FROM_STEP",
        "AGENTREPLAY_OVERRIDES",
        "AGENTREPLAY_MODEL",
        "AGENTREPLAY_REPORT",
        "AGENTREPLAY_BRANCH_NAME",
    ):
        monkeypatch.delenv(var, raising=False)
    db = tmp_path / "traces.db"
    monkeypatch.setenv("AGENTREPLAY_DB", str(db))
    return db


@pytest.fixture
def store(isolated_env: Path) -> Any:
    s = Store(isolated_env)
    yield s
    s.close()


# ------------------------------------------------------------- fake LLM clients


@dataclass
class FakeUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class FakeBlock:
    text: str
    type: str = "text"


@dataclass
class FakeMessage:
    content: list[FakeBlock]
    usage: FakeUsage
    model: str = "fake"


class FakeMessages:
    """Answers from a script; counts real calls so tests can prove replay made none."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def create(self, **kwargs: Any) -> FakeMessage:
        self.calls += 1
        text = self.replies[(self.calls - 1) % len(self.replies)]
        if text == "RAISE":
            raise TimeoutError("upstream timed out")
        return FakeMessage([FakeBlock(text)], FakeUsage(10, 5), kwargs.get("model", "fake"))


class FakeAnthropic:
    def __init__(self, replies: list[str]) -> None:
        self.messages = FakeMessages(replies)


@pytest.fixture
def fake_anthropic() -> type[FakeAnthropic]:
    return FakeAnthropic
