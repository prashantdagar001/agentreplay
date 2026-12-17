"""Compare two runs step by step and find where they diverge."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from typing import Any

from .models import Step
from .serialize import canonical_json

SAME = "same"
INPUT_CHANGED = "input_changed"
OUTPUT_CHANGED = "output_changed"
BOTH_CHANGED = "both_changed"
DIFFERENT_CALL = "different_call"
ONLY_A = "only_a"
ONLY_B = "only_b"


@dataclass
class StepDiff:
    seq: int
    status: str
    a: Step | None
    b: Step | None

    @property
    def changed(self) -> bool:
        return self.status != SAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "status": self.status,
            "a": self.a.to_dict() if self.a else None,
            "b": self.b.to_dict() if self.b else None,
        }


@dataclass
class RunDiff:
    rows: list[StepDiff]
    first_divergence: int | None

    @property
    def identical(self) -> bool:
        return self.first_divergence is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_divergence": self.first_divergence,
            "rows": [r.to_dict() for r in self.rows],
        }


def _result_key(step: Step) -> str:
    if step.error is not None:
        # Tracebacks contain file paths and line numbers; compare only what went wrong.
        return canonical_json(["error", step.error.get("type"), step.error.get("message")])
    return canonical_json(["ok", step.output])


def compare_steps(a: Step | None, b: Step | None) -> str:
    if a is None:
        return ONLY_B
    if b is None:
        return ONLY_A
    if a.kind != b.kind or a.name != b.name:
        return DIFFERENT_CALL
    inputs_same = a.fingerprint == b.fingerprint
    outputs_same = _result_key(a) == _result_key(b)
    if inputs_same and outputs_same:
        return SAME
    if inputs_same:
        return OUTPUT_CHANGED
    if outputs_same:
        return INPUT_CHANGED
    return BOTH_CHANGED


def diff_runs(a_steps: list[Step], b_steps: list[Step]) -> RunDiff:
    """Align two runs by step number and classify each pair.

    A branch keeps the original step numbers for its replayed prefix, so aligning by
    ``seq`` lines up the shared history and shows exactly where the branch went its own way.
    """
    a_by_seq = {s.seq: s for s in a_steps}
    b_by_seq = {s.seq: s for s in b_steps}
    rows: list[StepDiff] = []
    first: int | None = None
    for seq in sorted(set(a_by_seq) | set(b_by_seq)):
        a, b = a_by_seq.get(seq), b_by_seq.get(seq)
        status = compare_steps(a, b)
        rows.append(StepDiff(seq, status, a, b))
        if status != SAME and first is None:
            first = seq
    return RunDiff(rows, first)


def pretty(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str)


def text_diff(a: Any, b: Any, a_label: str = "a", b_label: str = "b", context: int = 3) -> str:
    """A unified diff of two JSON values, pretty-printed."""
    lines = difflib.unified_diff(
        pretty(a).splitlines(),
        pretty(b).splitlines(),
        fromfile=a_label,
        tofile=b_label,
        lineterm="",
        n=context,
    )
    return "\n".join(lines)
