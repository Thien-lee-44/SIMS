"""Choose how checked JSON is written when its bytes must match."""

from collections.abc import Callable
from enum import StrEnum
from typing import Final, cast

import rfc8785
from pydantic import BaseModel, JsonValue


class JsonFormat(StrEnum):
    RFC8785 = "rfc8785"


type JsonWriter = Callable[[object], bytes]


class JsonEncodingError(ValueError):
    """A JSON value cannot be written in the chosen format."""


def _write_standard_json(value: object) -> bytes:
    try:
        return rfc8785.dumps(cast(JsonValue, value))
    except rfc8785.CanonicalizationError as exc:
        raise JsonEncodingError(str(exc)) from exc


def choose_json_writer(format_name: str) -> JsonWriter:
    return {JsonFormat.RFC8785: _write_standard_json}[JsonFormat(format_name)]


write_stable_json: Final = choose_json_writer(JsonFormat.RFC8785)


def write_model_json(model: BaseModel) -> bytes:
    return write_stable_json(model.model_dump(mode="json"))
