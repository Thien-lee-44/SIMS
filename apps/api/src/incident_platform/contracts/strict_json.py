"""Read JSON with the checks required for saved records.

Reject duplicate keys, values outside the safe number range, invalid text,
and too many levels of nested data. Read UTF-8 without a byte order mark
(RFC 8259 and RFC 7493).
"""

import json
import math
from collections.abc import Mapping
from functools import partial
from typing import Final

from incident_platform.common.json_data import object_from_pairs
from incident_platform.contracts.errors import INVALID_UNICODE, ArtifactRejectedError

MAX_SAFE_INTEGER = 2**53 - 1
_MAX_SAFE_INTEGER_DIGITS = len(str(MAX_SAFE_INTEGER))
# Reader limit for controlled artifacts. Deeper documents are rejected before the
# recursive standard decoder runs, so they can never raise RecursionError.
MAX_JSON_DEPTH = 64
DUPLICATE_JSON_KEY: Final = "DUPLICATE_JSON_KEY"
INVALID_JSON: Final = "INVALID_JSON"
JSON_TOO_DEEP: Final = "JSON_TOO_DEEP"
NON_FINITE_NUMBER: Final = "NON_FINITE_NUMBER"
UNSAFE_INTEGER: Final = "UNSAFE_INTEGER"


STRICT_JSON_ERROR_CODES = frozenset(
    {
        DUPLICATE_JSON_KEY,
        INVALID_JSON,
        INVALID_UNICODE,
        JSON_TOO_DEEP,
        NON_FINITE_NUMBER,
        UNSAFE_INTEGER,
    }
)


class InvalidJsonError(ArtifactRejectedError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message}


def is_safe_integer(value: float) -> bool:
    return -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER


def _duplicate_key_error(key: str) -> InvalidJsonError:
    return InvalidJsonError(DUPLICATE_JSON_KEY, f"duplicate object key {key!r}")


_read_json_object = partial(object_from_pairs, duplicate_key_error=_duplicate_key_error)


def _parse_int(text: str) -> int:
    digits = len(text.lstrip("-"))
    if digits > _MAX_SAFE_INTEGER_DIGITS:
        # int() refuses tokens beyond 4300 digits with a bare ValueError; any token
        # this long is outside the safe range anyway.
        raise InvalidJsonError(UNSAFE_INTEGER, f"integer token with {digits} digits")
    value = int(text)
    if not is_safe_integer(value):
        raise InvalidJsonError(UNSAFE_INTEGER, f"integer {text} is outside ±(2^53−1)")
    return value


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise InvalidJsonError(NON_FINITE_NUMBER, f"number {text} is not finite")
    if not is_safe_integer(value):
        # Keep integers within ±(2^53−1). A float this large is
        # integer-valued and has already lost precision (e.g. 9007199254740993.0 or
        # 1e20, which never reach _parse_int), so it is rejected before validation.
        raise InvalidJsonError(UNSAFE_INTEGER, f"number {text} is outside ±(2^53−1)")
    return value


def _reject_constant(text: str) -> object:
    raise InvalidJsonError(NON_FINITE_NUMBER, f"{text} is not a JSON number")


def _nesting_depth_exceeds(text: str, limit: int) -> bool:
    """Linear scan for container depth, skipping brackets inside strings."""
    if text.count("[") + text.count("{") <= limit:
        return False
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return True
        elif char in "]}":
            depth -= 1
    return False


def strict_json_loads(raw: str | bytes) -> object:
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidJsonError(INVALID_JSON, f"not valid UTF-8: {exc.reason}") from exc
    else:
        text = raw
    if text.startswith("\ufeff"):
        raise InvalidJsonError(INVALID_JSON, "a byte order mark is not allowed")
    if _nesting_depth_exceeds(text, MAX_JSON_DEPTH):
        raise InvalidJsonError(JSON_TOO_DEEP, f"nesting deeper than {MAX_JSON_DEPTH} levels")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_read_json_object,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise InvalidJsonError(INVALID_JSON, exc.msg) from exc
    # A \ud800-style escape decodes to a lone surrogate, which is not a Unicode
    # scalar value and has no UTF-8 encoding.
    problem = find_json_value_problem(value)
    if problem is not None:
        raise InvalidJsonError(INVALID_UNICODE, problem)
    return value


def _unicode_problem(text: str) -> str | None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return f"string {text!r} contains a lone surrogate"
    return None


def find_json_value_problem(value: object, depth: int = 1) -> str | None:
    """Return why a decoded value is not an I-JSON value, or None if it is.

    Needed for artifacts built in Python rather than decoded by strict_json_loads.
    Tuples count as arrays. `depth` is the container level `value` would occupy, and
    only containers count, exactly as in the decoder's pre-scan: 64 nested arrays
    holding a number are allowed, a 65th array is not. A deeper Python value yields a
    problem instead of a RecursionError.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        return _unicode_problem(value)
    if isinstance(value, int):
        # No value in the message: formatting an int beyond 4300 digits raises.
        return None if is_safe_integer(value) else "integer is outside ±(2^53−1)"
    if isinstance(value, float):
        if not math.isfinite(value):
            return f"number {value} is not finite"
        return None if is_safe_integer(value) else "number is outside ±(2^53−1)"
    if isinstance(value, (list, tuple, Mapping)) and depth > MAX_JSON_DEPTH:
        return f"nesting deeper than {MAX_JSON_DEPTH} levels"
    if isinstance(value, (list, tuple)):
        for item in value:
            problem = find_json_value_problem(item, depth + 1)
            if problem is not None:
                return problem
        return None
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                return f"object key {key!r} is not a string"
            problem = _unicode_problem(key) or find_json_value_problem(item, depth + 1)
            if problem is not None:
                return problem
        return None
    return f"{type(value).__name__} is not a JSON value"
