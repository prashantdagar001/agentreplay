"""Agent Replay: record, replay and branch AI agent runs locally, then turn failures into tests.

import agentreplay as ar

client = ar.wrap_anthropic(Anthropic())

@ar.trace_tool
def search(query: str) -> list[str]: ...

with ar.record("support-bot"):
    run_agent(client, "Where is my order?")
"""

from .errors import (
    AgentReplayError,
    NotReplayableError,
    RecordingExhausted,
    ReplayedError,
    ReplayMismatchError,
    RunNotFoundError,
)
from .integrations import wrap_anthropic, wrap_openai
from .pricing import set_pricing
from .redact import add_redaction_key, add_redaction_pattern
from .session import (
    Mode,
    ReplayReport,
    Session,
    branch,
    capture,
    current_session,
    now,
    record,
    replay,
    uuid4,
)
from .store import Store
from .tools import trace_tool

__version__ = "0.1.0"

__all__ = [
    "AgentReplayError",
    "Mode",
    "NotReplayableError",
    "RecordingExhausted",
    "ReplayMismatchError",
    "ReplayReport",
    "ReplayedError",
    "RunNotFoundError",
    "Session",
    "Store",
    "__version__",
    "add_redaction_key",
    "add_redaction_pattern",
    "branch",
    "capture",
    "current_session",
    "now",
    "record",
    "replay",
    "set_pricing",
    "trace_tool",
    "uuid4",
    "wrap_anthropic",
    "wrap_openai",
]
