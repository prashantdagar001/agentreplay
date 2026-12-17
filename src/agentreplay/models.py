"""Data model: a Run is one execution of an agent; a Step is one recorded call inside it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

RUN_STATUSES = ("running", "ok", "error")
STEP_KINDS = ("llm", "tool", "capture")


@dataclass
class Run:
    id: str
    name: str
    status: str = "running"
    mode: str = "record"  # "record" or "branch"
    created_at: float = 0.0
    finished_at: float | None = None
    parent_run_id: str | None = None
    branch_from_step: int | None = None
    seed: int | None = None
    command: list[str] = field(default_factory=list)
    cwd: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.finished_at is None:
            return None
        return (self.finished_at - self.created_at) * 1000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Step:
    run_id: str
    seq: int
    kind: str
    name: str
    fingerprint: str
    inputs: Any
    parent_seq: int | None = None
    output: Any = None
    error: dict[str, Any] | None = None
    started_at: float = 0.0
    latency_ms: float = 0.0
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})
