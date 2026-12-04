"""Read strict JSON and save complete files without partial overwrites."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import uuid4

import rfc8785

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


def json_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {str(key): json_value(item) for key, item in value.items()}
    raise TypeError("Expected a JSON value")


def number(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def integer(value: object) -> int:
    if type(value) is not int:
        raise TypeError("Expected an integer")
    return value


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("JSON contains a repeated key")
        value[key] = item
    return value


def _constant(value: str) -> object:
    raise ValueError("JSON contains a non-finite number")


def parse_json(value: str | bytes) -> object:
    result: object = json.loads(value, object_pairs_hook=_pairs, parse_constant=_constant)
    rfc8785.dumps(json_value(result))
    return result


def read_json(path: Path) -> object:
    return parse_json(path.read_bytes())


def as_object(value: object, name: str = "value") -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return cast(dict[str, object], value)


def write_json(path: Path, value: object) -> None:
    rfc8785.dumps(json_value(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(value: object) -> str:
    return hashlib.sha256(rfc8785.dumps(json_value(value))).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redact(value: object, secret: str) -> object:
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {str(key): redact(item, secret) for key, item in value.items()}
    return value

