"""Wrappers for the OpenAI and Anthropic Python SDKs.

We wrap a *client instance* rather than patching the SDK globally: only clients you pass to
``wrap_openai`` / ``wrap_anthropic`` are traced, nothing else in the process changes, and
the wrappers keep working across SDK versions because they rely only on the public
``client.chat.completions.create`` / ``client.messages.create`` methods.

Neither SDK is a dependency of Agent Replay; any object with the same shape works, which is
also how the test suite runs without network access.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, TypeVar

from .errors import NotReplayableError
from .session import Mode, aexecute, current_session, execute

C = TypeVar("C")
_WRAPPED_FLAG = "__agentreplay_wrapped__"


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def usage_from_response(resp: Any) -> tuple[int | None, int | None]:
    """Token counts from an OpenAI or Anthropic response (or a replayed dict)."""
    usage = _get(resp, "usage")
    if usage is None:
        return None, None
    in_tok = _get(usage, "input_tokens")
    if in_tok is None:
        in_tok = _get(usage, "prompt_tokens")
    out_tok = _get(usage, "output_tokens")
    if out_tok is None:
        out_tok = _get(usage, "completion_tokens")
    return (
        int(in_tok) if isinstance(in_tok, (int, float)) else None,
        int(out_tok) if isinstance(out_tok, (int, float)) else None,
    )


def _check_streaming(name: str, kwargs: dict[str, Any]) -> bool:
    """Return True if the call should bypass tracing (streaming is not supported yet)."""
    if not kwargs.get("stream"):
        return False
    session = current_session()
    if session is None:
        return True
    if session.mode != Mode.RECORD:
        raise NotReplayableError(
            f"{name} was called with stream=True. Streaming calls are not recorded, so they "
            "cannot be replayed. Record without streaming to replay this run."
        )
    warnings.warn(
        f"agentreplay: {name}(stream=True) is not recorded; replaying this run will fail.",
        stacklevel=3,
    )
    return True


def _wrap_method(owner: Any, attr: str, step_name: str) -> None:
    original = getattr(owner, attr)
    if getattr(original, _WRAPPED_FLAG, False):
        return

    if inspect.iscoroutinefunction(original):

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if args or _check_streaming(step_name, kwargs):
                return await original(*args, **kwargs)
            return await aexecute(
                "llm",
                step_name,
                dict(kwargs),
                lambda inputs: original(**inputs),
                usage=usage_from_response,
            )

        setattr(async_wrapper, _WRAPPED_FLAG, True)
        setattr(owner, attr, async_wrapper)
        return

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if args or _check_streaming(step_name, kwargs):
            return original(*args, **kwargs)
        return execute(
            "llm",
            step_name,
            dict(kwargs),
            lambda inputs: original(**inputs),
            usage=usage_from_response,
        )

    setattr(wrapper, _WRAPPED_FLAG, True)
    setattr(owner, attr, wrapper)


def wrap_openai(client: C) -> C:
    """Trace ``client.chat.completions.create`` (and ``client.responses.create`` if present).

    Works with ``OpenAI`` and ``AsyncOpenAI`` clients. Returns the same client.
    """
    _wrap_method(client.chat.completions, "create", "openai.chat.completions.create")  # type: ignore[attr-defined]
    responses = getattr(client, "responses", None)
    if responses is not None and hasattr(responses, "create"):
        _wrap_method(responses, "create", "openai.responses.create")
    return client


def wrap_anthropic(client: C) -> C:
    """Trace ``client.messages.create``. Works with ``Anthropic`` and ``AsyncAnthropic``."""
    _wrap_method(client.messages, "create", "anthropic.messages.create")  # type: ignore[attr-defined]
    return client
