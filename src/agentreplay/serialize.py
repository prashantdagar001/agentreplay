"""Turn Python objects into JSON for storage, and back again for replay.

Design notes
------------
* Plain JSON values (None, bool, int, float, str, list, dict with str keys) are stored as-is,
  so traces stay readable in the UI and in exported fixtures.
* Everything else is wrapped in a small tagged dict: ``{"__ar_type__": "<kind>", ...}``.
  Pydantic models (which is what the OpenAI and Anthropic SDKs return) and dataclasses keep
  their class path so replay can hand the agent the same type it got when recording.
* Rebuilding a class means importing it. A trace file could come from anywhere, so we only
  rebuild classes whose module is *already imported* by the running program. Anything else
  comes back as an :class:`AttrDict`, which still supports ``obj.attr`` access. Replaying a
  trace therefore never imports code the program did not already import.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import re
import sys
import uuid
from pathlib import PurePath
from typing import Any

from .errors import ReplayedError

TYPE_KEY = "__ar_type__"
_MAX_DEPTH = 60
_ADDRESS_RE = re.compile(r" at 0x[0-9a-fA-F]+")


def type_path(obj_or_cls: Any) -> str:
    cls = obj_or_cls if isinstance(obj_or_cls, type) else type(obj_or_cls)
    return f"{cls.__module__}:{cls.__qualname__}"


def _stable_repr(obj: Any) -> str:
    try:
        text = repr(obj)
    except Exception:  # pragma: no cover - a broken __repr__ should not break recording
        text = f"<unreprable {type_path(obj)}>"
    # Memory addresses change on every run and would break fingerprints.
    return _ADDRESS_RE.sub("", text)[:2000]


def to_jsonable(obj: Any, _depth: int = 0) -> Any:
    """Convert ``obj`` into a JSON-compatible structure."""
    if _depth > _MAX_DEPTH:
        return {TYPE_KEY: "repr", "class": type_path(obj), "repr": "<max depth reached>"}
    d = _depth + 1

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else {TYPE_KEY: "float", "value": repr(obj)}
    if isinstance(obj, list):
        return [to_jsonable(x, d) for x in obj]
    if isinstance(obj, tuple) and not hasattr(obj, "_fields"):
        return {TYPE_KEY: "tuple", "items": [to_jsonable(x, d) for x in obj]}
    if isinstance(obj, dict):
        if TYPE_KEY not in obj and all(isinstance(k, str) for k in obj):
            return {k: to_jsonable(v, d) for k, v in obj.items()}
        return {
            TYPE_KEY: "dict",
            "items": [[to_jsonable(k, d), to_jsonable(v, d)] for k, v in obj.items()],
        }
    if isinstance(obj, (set, frozenset)):
        items = [to_jsonable(x, d) for x in obj]
        items.sort(key=canonical_json)  # sets have no order; sort so fingerprints are stable
        return {TYPE_KEY: "set", "items": items}
    if isinstance(obj, (bytes, bytearray)):
        return {TYPE_KEY: "bytes", "b64": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, uuid.UUID):
        return {TYPE_KEY: "uuid", "value": str(obj)}
    if isinstance(obj, _dt.datetime):
        return {TYPE_KEY: "datetime", "value": obj.isoformat()}
    if isinstance(obj, _dt.date):
        return {TYPE_KEY: "date", "value": obj.isoformat()}
    if isinstance(obj, PurePath):
        return {TYPE_KEY: "path", "value": str(obj)}
    if isinstance(obj, BaseException):
        return {TYPE_KEY: "exception", **error_to_dict(obj, with_traceback=False)}

    # Pydantic v2 models (OpenAI / Anthropic SDK responses).
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump) and not isinstance(obj, type):
        try:
            data = model_dump(mode="json")
        except Exception:
            data = None
        if data is not None:
            return {TYPE_KEY: "pydantic", "class": type_path(obj), "data": data}

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            TYPE_KEY: "dataclass",
            "class": type_path(obj),
            "fields": {
                f.name: to_jsonable(getattr(obj, f.name), d) for f in dataclasses.fields(obj)
            },
        }

    if isinstance(obj, tuple):  # namedtuple
        return {TYPE_KEY: "tuple", "items": [to_jsonable(x, d) for x in obj]}

    return {TYPE_KEY: "repr", "class": type_path(obj), "repr": _stable_repr(obj)}


def _loaded_class(path: str) -> type | None:
    """Return the class named by ``module:qualname`` if its module is already imported."""
    module_name, _, qualname = path.partition(":")
    if not qualname or "<locals>" in qualname:
        return None
    module = sys.modules.get(module_name)
    if module is None:
        return None
    obj: Any = module
    for part in qualname.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj if isinstance(obj, type) else None


def from_jsonable(data: Any) -> Any:
    """Inverse of :func:`to_jsonable`."""
    if isinstance(data, list):
        return [from_jsonable(x) for x in data]
    if not isinstance(data, dict):
        return data
    kind = data.get(TYPE_KEY)
    if kind is None:
        return {k: from_jsonable(v) for k, v in data.items()}

    if kind == "tuple":
        return tuple(from_jsonable(x) for x in data["items"])
    if kind == "dict":
        return {_hashable(from_jsonable(k)): from_jsonable(v) for k, v in data["items"]}
    if kind == "set":
        return {_hashable(from_jsonable(x)) for x in data["items"]}
    if kind == "float":
        return float(data["value"])
    if kind == "bytes":
        return base64.b64decode(data["b64"])
    if kind == "uuid":
        return uuid.UUID(data["value"])
    if kind == "datetime":
        return _dt.datetime.fromisoformat(data["value"])
    if kind == "date":
        return _dt.date.fromisoformat(data["value"])
    if kind == "path":
        from pathlib import Path

        return Path(data["value"])
    if kind == "exception":
        return error_from_dict(data)
    if kind == "pydantic":
        cls = _loaded_class(data["class"])
        validate = getattr(cls, "model_validate", None)
        if callable(validate):
            try:
                return validate(data["data"])
            except Exception:
                pass
        return AttrDict.wrap(data["data"])
    if kind == "dataclass":
        fields = {k: from_jsonable(v) for k, v in data["fields"].items()}
        cls = _loaded_class(data["class"])
        if cls is not None and dataclasses.is_dataclass(cls):
            # Bypass __init__ so init=False fields and frozen dataclasses both work.
            inst = cls.__new__(cls)
            for k, v in fields.items():
                object.__setattr__(inst, k, v)
            return inst
        return AttrDict.wrap(fields)
    if kind == "repr":
        return data["repr"]
    return {k: from_jsonable(v) for k, v in data.items()}


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    return value


class AttrDict(dict[str, Any]):
    """A dict that also allows attribute access, used when a class cannot be rebuilt.

    ``resp.choices[0].message.content`` keeps working on a replayed response even if the
    SDK that produced it is not installed.
    """

    @classmethod
    def wrap(cls, value: Any) -> Any:
        if isinstance(value, dict) and not isinstance(value, AttrDict):
            return cls({k: cls.wrap(v) for k, v in value.items()})
        if isinstance(value, list):
            return [cls.wrap(v) for v in value]
        return value

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# ---------------------------------------------------------------- exceptions


def error_to_dict(exc: BaseException, *, with_traceback: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"type": type_path(exc), "message": str(exc)}
    if with_traceback:
        import traceback

        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        out["traceback"] = tb[-8000:]
    return out


def error_from_dict(data: dict[str, Any]) -> BaseException:
    """Rebuild a recorded exception so ``except SomeError`` in user code still matches."""
    cls = _loaded_class(data.get("type", ""))
    message = data.get("message", "")
    if cls is not None and issubclass(cls, BaseException):
        try:
            # Many SDK exceptions need extra constructor arguments (request, body, ...).
            # Creating the instance without calling __init__ keeps the type, which is what
            # matters for ``except`` clauses.
            exc = cls.__new__(cls)
            BaseException.__init__(exc, message)
            return exc
        except Exception:
            pass
    return ReplayedError(data.get("type", "unknown"), message)


# ---------------------------------------------------------------- hashing


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def fingerprint(kind: str, name: str, inputs: Any) -> str:
    """A short, stable hash of a call. Two calls with the same fingerprint are the same call."""
    digest = hashlib.sha256(canonical_json([kind, name, inputs]).encode("utf-8")).hexdigest()
    return digest[:16]
