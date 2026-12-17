"""Exceptions raised by Agent Replay."""

from __future__ import annotations

from typing import Any


class AgentReplayError(Exception):
    """Base class for all Agent Replay errors."""


class RunNotFoundError(AgentReplayError):
    """The run id (or prefix) does not match any recorded run."""


class ReplayMismatchError(AgentReplayError):
    """The code made a different call from the one in the recording.

    This is the signal that the run has diverged from the recording: either the code
    changed, or something non-deterministic was not captured.
    """

    def __init__(
        self,
        message: str,
        *,
        seq: int | None = None,
        expected: dict[str, Any] | None = None,
        actual: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.seq = seq
        self.expected = expected
        self.actual = actual

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": str(self),
            "seq": self.seq,
            "expected": self.expected,
            "actual": self.actual,
        }


class ReplayedError(AgentReplayError):
    """Stands in for a recorded exception whose original class could not be rebuilt."""

    def __init__(self, original_type: str, message: str) -> None:
        super().__init__(f"{original_type}: {message}")
        self.original_type = original_type
        self.original_message = message


class NotReplayableError(AgentReplayError):
    """The call cannot be replayed (for example a streaming LLM call)."""


class RecordingExhausted(BaseException):
    """Raised inside the program when a stop-at-end replay runs out of recorded steps.

    It derives from BaseException so an ``except Exception`` in the agent does not swallow
    it; ``record()`` catches it and ends the run cleanly.
    """
