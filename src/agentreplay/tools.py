"""The ``@trace_tool`` decorator."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar, overload

from .session import aexecute, execute

F = TypeVar("F", bound=Callable[..., Any])


@overload
def trace_tool(fn: F) -> F: ...
@overload
def trace_tool(*, name: str | None = None) -> Callable[[F], F]: ...


def trace_tool(fn: Any = None, *, name: str | None = None) -> Any:
    """Record calls to a tool function. Works on sync and async functions.

        @trace_tool
        def search(query: str) -> list[str]: ...

        @trace_tool(name="weather")
        async def get_weather(city: str) -> dict: ...

    On replay the function body does not run: the recorded return value (or exception) is
    returned instead.
    """

    def decorate(func: F) -> F:
        tool_name = name or func.__name__

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await aexecute(
                    "tool",
                    tool_name,
                    {"args": list(args), "kwargs": kwargs},
                    lambda _inputs: func(*args, **kwargs),
                )

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return execute(
                "tool",
                tool_name,
                {"args": list(args), "kwargs": kwargs},
                lambda _inputs: func(*args, **kwargs),
            )

        return wrapper  # type: ignore[return-value]

    if fn is not None:
        return decorate(fn)
    return decorate
