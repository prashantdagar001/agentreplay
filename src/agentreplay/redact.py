"""Remove secrets before anything is written to disk."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

REDACTED = "[REDACTED]"

DEFAULT_PATTERNS: list[str] = [
    r"sk-ant-[A-Za-z0-9_\-]{10,}",  # Anthropic
    r"sk-[A-Za-z0-9_\-]{16,}",  # OpenAI and similar
    r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}",  # Authorization headers
    r"AKIA[0-9A-Z]{16}",  # AWS access key ids
    r"gh[pousr]_[A-Za-z0-9]{30,}",  # GitHub tokens
    r"AIza[0-9A-Za-z_\-]{35}",  # Google API keys
    r"xox[baprs]-[A-Za-z0-9\-]{10,}",  # Slack tokens
]

DEFAULT_KEYS: set[str] = {
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "authorization",
    "password",
    "passwd",
    "secret",
    "client_secret",
    "token",
    "access_token",
    "refresh_token",
    "private_key",
}


class Redactor:
    """Replaces secrets in JSON-compatible data.

    Two rules: any string matching a secret pattern is masked, and any dict value whose key
    looks sensitive (``api_key``, ``authorization``, ...) is masked entirely.
    """

    def __init__(
        self,
        patterns: Iterable[str] = DEFAULT_PATTERNS,
        keys: Iterable[str] = DEFAULT_KEYS,
    ) -> None:
        self.patterns = [re.compile(p) for p in patterns]
        self.keys = {k.lower() for k in keys}

    def add_pattern(self, pattern: str) -> None:
        self.patterns.append(re.compile(pattern))

    def add_key(self, key: str) -> None:
        self.keys.add(key.lower())

    def redact(self, value: Any) -> Any:
        if isinstance(value, str):
            for pattern in self.patterns:
                value = pattern.sub(REDACTED, value)
            return value
        if isinstance(value, list):
            return [self.redact(v) for v in value]
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in value.items():
                if isinstance(k, str) and k.lower() in self.keys and v is not None:
                    out[k] = REDACTED
                else:
                    out[k] = self.redact(v)
            return out
        return value


_default = Redactor()


def default_redactor() -> Redactor:
    return _default


def add_redaction_pattern(pattern: str) -> None:
    """Add a regex; matching text is masked in every trace recorded afterwards."""
    _default.add_pattern(pattern)


def add_redaction_key(key: str) -> None:
    """Mask the value of every dict entry with this key (case-insensitive)."""
    _default.add_key(key)
