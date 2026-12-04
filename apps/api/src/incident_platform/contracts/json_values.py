"""JSON values that stay unchanged after validation."""

from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Self, cast

from pydantic import GetCoreSchemaHandler, JsonValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from incident_platform.contracts.errors import INVALID_JSON_VALUE
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH, find_json_value_problem

type ReadOnlyJsonValue = (
    None | bool | int | float | str | tuple[ReadOnlyJsonValue, ...] | ReadOnlyJsonObject
)


def find_raw_tuple_problem(value: object, depth: int = 1) -> str | None:
    """Reject tuples before Pydantic can read them as JSON arrays.

    A tuple can hold an array after the reader has checked it and made a read-only
    copy. Inputs must use JSON lists.
    """
    if depth > MAX_JSON_DEPTH:
        return None  # The depth check reports values nested too deeply.
    if isinstance(value, tuple):
        return "tuple is not a JSON value"
    if isinstance(value, list):
        for item in value:
            problem = find_raw_tuple_problem(item, depth + 1)
            if problem is not None:
                return problem
    elif isinstance(value, Mapping):
        for item in value.values():
            problem = find_raw_tuple_problem(item, depth + 1)
            if problem is not None:
                return problem
    return None


def copy_read_only_json(value: object) -> ReadOnlyJsonValue:
    """Make a read-only copy of checked JSON values."""
    if isinstance(value, ReadOnlyJsonObject):
        return value
    if isinstance(value, Mapping):
        return ReadOnlyJsonObject(value)
    if isinstance(value, (list, tuple)):
        return tuple(copy_read_only_json(item) for item in value)
    return cast(None | bool | int | float | str, value)


def copy_plain_json(value: object) -> JsonValue:
    """Copy JSON values into objects and lists that the writer can save."""
    if isinstance(value, Mapping):
        return {key: copy_plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [copy_plain_json(item) for item in value]
    return cast(JsonValue, value)


class ReadOnlyJsonObject(Mapping[str, ReadOnlyJsonValue]):
    """Deeply immutable JSON object that remains copyable and picklable."""

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, object]) -> None:
        self._items = MappingProxyType(
            {key: copy_read_only_json(item) for key, item in items.items()}
        )

    def __getitem__(self, key: str) -> ReadOnlyJsonValue:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"ReadOnlyJsonObject({dict(self._items)!r})"

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        return self

    def __reduce__(self) -> tuple[type["ReadOnlyJsonObject"], tuple[dict[str, ReadOnlyJsonValue]]]:
        return (ReadOnlyJsonObject, (dict(self._items),))

    def to_dict(self) -> dict[str, JsonValue]:
        return {key: copy_plain_json(item) for key, item in self.items()}

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        # EvidenceRecord uses this class directly. The scenario reader uses a
        # different nesting limit for the same data.
        def as_json(value: object) -> ReadOnlyJsonObject:
            if not isinstance(value, Mapping):
                raise PydanticCustomError("dict_type", "Input should be a valid dictionary")
            try:
                return check_and_copy_json_object(value, document_depth=3)
            except (TypeError, ValueError) as exc:
                raise PydanticCustomError(
                    INVALID_JSON_VALUE, "{problem}", {"problem": str(exc)}
                ) from exc

        json_object_schema = handler.generate_schema(dict[str, JsonValue])
        return core_schema.no_info_plain_validator_function(
            as_json,
            json_schema_input_schema=json_object_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                cls.to_dict, return_schema=json_object_schema
            ),
        )


def check_and_copy_json_object(
    value: object, *, document_depth: int, reject_raw_tuples: bool = True
) -> ReadOnlyJsonObject:
    """Check a JSON object at its position in the document and make a read-only copy.

    Count nested levels from the top of the document so objects inside other
    fields follow the same limit.
    """
    raw: object = value.to_dict() if isinstance(value, ReadOnlyJsonObject) else value
    problem = find_raw_tuple_problem(raw) if reject_raw_tuples else None
    problem = problem or find_json_value_problem(raw, document_depth)
    if problem is not None:
        raise ValueError(problem)
    if not isinstance(raw, dict):
        raise TypeError("expected a JSON object")
    return ReadOnlyJsonObject(cast(dict[str, JsonValue], raw))
