"""Check trace fields before copying them from the source."""

from collections.abc import Iterable, Mapping

from pydantic import BaseModel

from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import INVALID_JSON, MAX_JSON_DEPTH
from incident_platform.tracing.errors import TRACE_RESULT_MISMATCH, TraceValidationError


def trace_source(value: object) -> object:
    _check(value, (), set(), 1)
    return copy_source_values(value)


def _check(value: object, path: tuple[str | int, ...], ancestors: set[int], depth: int) -> None:
    if not isinstance(value, (BaseModel, Mapping, tuple, list)):
        return
    if depth > MAX_JSON_DEPTH or id(value) in ancestors:
        raise TraceValidationError(INVALID_JSON, path)
    ancestors.add(id(value))
    try:
        children: Iterable[tuple[object, object]]
        if isinstance(value, BaseModel):
            try:
                fields = object.__getattribute__(value, "__dict__")
                extras = object.__getattribute__(value, "__pydantic_extra__")
                private = object.__getattribute__(value, "__pydantic_private__")
                present = object.__getattribute__(value, "__pydantic_fields_set__")
            except AttributeError:
                raise TraceValidationError(TRACE_RESULT_MISMATCH, path) from None
            # Exact built-in containers are checked before any custom method can
            # run; even declared keys in metadata cannot overwrite source fields.
            if (
                type(fields) is not dict
                or type(present) is not set
                or any(
                    store is not None and (type(store) is not dict or bool(store))
                    for store in (extras, private)
                )
            ):
                raise TraceValidationError(TRACE_RESULT_MISMATCH, path)
            if any(type(name) is not str or name.startswith("_") for name in fields) or any(
                type(name) is not str or name not in type(value).model_fields or name not in fields
                for name in present
            ):
                raise TraceValidationError(TRACE_RESULT_MISMATCH, path)
            children = fields.items()
        elif isinstance(value, Mapping):
            children = value.items()
        else:
            children = enumerate(value)
        for key, child in children:
            # Unknown/non-string object keys never become a trace location value.
            if not isinstance(key, (str, int)):
                raise TraceValidationError(INVALID_JSON, path)
            _check(child, (*path, key), ancestors, depth + 1)
    finally:
        ancestors.remove(id(value))
