"""Strict JSON and durable immutable study artifacts, independent of SIMS."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TypeAlias, cast

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]


def unique_object(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON value: {value}")


def loads(text: str) -> Json:
    return cast(
        Json,
        json.loads(
            text, object_pairs_hook=unique_object, parse_constant=reject_constant
        ),
    )


def encoded(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(encoded(value)).hexdigest()


def read(path: Path) -> Json:
    return loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value: object) -> str:
    data = encoded(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(data).hexdigest()


def replace_progress(path: Path, value: object) -> None:
    temporary = path.with_suffix(".next")
    with temporary.open("wb") as stream:
        stream.write(encoded(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def object_map(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Expected an object with text keys")
    return dict(value)


def object_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("Expected an array")
    return list(value)


def text_value(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected text")
    return value


def integer_value(value: object) -> int:
    if type(value) is not int:
        raise ValueError("Expected a whole number")
    return value


def write_or_check(path: Path, value: object) -> str:
    """Reuse only an identical preparation record before a paid reservation."""
    if path.exists():
        if read(path) != value:
            raise ValueError("Saved preparation differs from the requested content")
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return write_new(path, value)
