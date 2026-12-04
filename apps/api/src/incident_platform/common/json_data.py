"""JSON operations used by readers and writers with different rules."""

import json
from collections.abc import Callable


def _duplicate_key_error(_key: str) -> ValueError:
    return ValueError("duplicate JSON key")


def object_from_pairs(
    pairs: list[tuple[str, object]], *,
    duplicate_key_error: Callable[[str], Exception] = _duplicate_key_error,
) -> dict[str, object]:
    """Build an object, reporting repeated keys in the reader's error format."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise duplicate_key_error(key)
        result[key] = value
    return result


def formatted_json_bytes(value: object) -> bytes:
    """Write sorted, indented UTF-8 JSON followed by a newline."""
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
