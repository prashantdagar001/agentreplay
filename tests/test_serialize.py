from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentreplay.errors import ReplayedError
from agentreplay.serialize import (
    AttrDict,
    error_from_dict,
    error_to_dict,
    fingerprint,
    from_jsonable,
    to_jsonable,
)


@dataclass
class Inner:
    value: int


@dataclass
class Outer:
    name: str
    inner: Inner
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Frozen:
    x: int


class FakePydantic:
    """Duck-types the two pydantic methods we rely on."""

    def __init__(self, text: str) -> None:
        self.text = text

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"text": self.text}

    @classmethod
    def model_validate(cls, data: dict[str, Any]) -> FakePydantic:
        return cls(data["text"])


def roundtrip(value: Any) -> Any:
    return from_jsonable(json.loads(json.dumps(to_jsonable(value))))


def test_plain_json_is_stored_as_is() -> None:
    value = {"a": [1, 2.5, "x", None, True], "b": {"c": "d"}}
    assert to_jsonable(value) == value
    assert roundtrip(value) == value


def test_python_types_roundtrip() -> None:
    value = {
        "tuple": (1, 2),
        "set": {3, 1, 2},
        "bytes": b"\x00\xff",
        "uuid": uuid.UUID(int=7),
        "when": dt.datetime(2026, 1, 2, 3, 4, 5),
        "day": dt.date(2026, 1, 2),
        "path": Path("a/b.txt"),
        "nan": float("inf"),
        "int_keys": {1: "one"},
    }
    assert roundtrip(value) == value


def test_dataclasses_rebuild_to_same_type() -> None:
    value = Outer("x", Inner(3), ["t"])
    back = roundtrip(value)
    assert isinstance(back, Outer) and isinstance(back.inner, Inner)
    assert back == value
    assert roundtrip(Frozen(1)) == Frozen(1)


def test_pydantic_like_models_rebuild() -> None:
    back = roundtrip(FakePydantic("hi"))
    assert isinstance(back, FakePydantic) and back.text == "hi"


def test_unknown_class_falls_back_to_attrdict() -> None:
    data = {
        "__ar_type__": "pydantic",
        "class": "not_imported_module:Thing",
        "data": {"a": {"b": 1}},
    }
    back = from_jsonable(data)
    assert isinstance(back, AttrDict)
    assert back.a.b == 1


def test_classes_from_unimported_modules_are_never_imported() -> None:
    import sys

    data = {"__ar_type__": "dataclass", "class": "antigravity:Thing", "fields": {}}
    from_jsonable(data)
    assert "antigravity" not in sys.modules


def test_repr_fallback_strips_memory_addresses() -> None:
    class Opaque:
        pass

    one, two = to_jsonable(Opaque()), to_jsonable(Opaque())
    assert one == two
    assert "0x" not in one["repr"]


def test_exceptions_keep_their_type() -> None:
    err = error_from_dict(error_to_dict(KeyError("missing")))
    assert isinstance(err, KeyError)

    class Custom(Exception):
        def __init__(self, a: int, b: int) -> None:
            super().__init__(a, b)

    # A class defined in a function cannot be imported, so we get a stand-in.
    stand_in = error_from_dict(error_to_dict(Custom(1, 2)))
    assert isinstance(stand_in, ReplayedError)


def test_fingerprint_is_stable_and_order_independent() -> None:
    a = fingerprint("tool", "f", {"x": 1, "y": [1, 2]})
    b = fingerprint("tool", "f", {"y": [1, 2], "x": 1})
    assert a == b
    assert a != fingerprint("tool", "f", {"x": 2, "y": [1, 2]})
    assert a != fingerprint("tool", "g", {"x": 1, "y": [1, 2]})
