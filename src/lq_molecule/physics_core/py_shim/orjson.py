"""Minimal stdlib-backed fallback for `orjson` used by IPC framing when native `orjson` is absent."""
from __future__ import annotations

import json
from typing import Any

OPT_NON_STR_KEYS = 1
OPT_SERIALIZE_NUMPY = 2
OPT_INDENT_2 = 4


def _default_serializer(obj: Any):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps(obj: Any, option: int = 0, default=None) -> bytes:
    indent = 2 if (option & OPT_INDENT_2) else None
    ser = default or _default_serializer
    return json.dumps(obj, indent=indent, separators=(",", ":") if indent is None else None, default=ser).encode("utf-8")


def loads(data: bytes | bytearray | memoryview | str) -> Any:
    if isinstance(data, memoryview):
        data = data.tobytes()
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8")
    return json.loads(data)
