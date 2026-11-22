"""DT-internal model detachment shared by source and query boundaries."""

from pydantic import BaseModel
from pydantic_core import PydanticCustomError


def _model_fields_without_metadata(value: BaseModel) -> dict[str, object]:
    """Never merge metadata into declared values or lose subclass source fields."""
    try:
        fields = vars(value)
        extras = object.__getattribute__(value, "__pydantic_extra__")
        private = object.__getattribute__(value, "__pydantic_private__")
        fields_set = object.__getattribute__(value, "__pydantic_fields_set__")
    except (AttributeError, TypeError) as exc:
        raise PydanticCustomError(
            "extra_forbidden", "model metadata is missing or malformed"
        ) from exc
    # Empty stores and None carry no data. Nonempty stores must reject before
    # detachment: even a registered field name in either store is untrusted.
    if any(
        store is not None and (type(store) is not dict or bool(store))
        for store in (extras, private)
    ):
        raise PydanticCustomError("extra_forbidden", "extra/private model metadata is forbidden")
    if (
        type(fields) is not dict
        or type(fields_set) is not set
        or any(
            type(name) is not str or name not in type(value).model_fields or name not in fields
            for name in fields_set
        )
        or any(type(name) is not str or name.startswith("_") for name in fields)
    ):
        raise PydanticCustomError("extra_forbidden", "model field metadata is malformed")
    # Keep every actual attribute, including source-subclass fields. The exact
    # destination model must reject unregistered fields rather than discard them.
    return dict(fields)
