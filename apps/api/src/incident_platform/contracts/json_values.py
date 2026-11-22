"""Shared immutable JSON values for validated contract objects."""

from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Self, cast

from pydantic import GetCoreSchemaHandler, JsonValue
from pydantic_core import CoreSchema, PydanticCustomError, core_schema

from incident_platform.contracts.strict_json import MAX_JSON_DEPTH, find_json_value_problem

type FrozenJsonValue = (
    None | bool | int | float | str | tuple[FrozenJsonValue, ...] | FrozenJsonObject
)


def find_raw_tuple_problem(value: object, depth: int = 1) -> str | None:
    """Reject caller-supplied tuples before Pydantic can coerce them to arrays.

    Tuples represent arrays only after a JSON document has passed validation and
    been frozen. Accepting a raw tuple would make Python-only input broader than
    the serialized contract.
    """
    if depth > MAX_JSON_DEPTH:
        return None  # The shared depth check reports this deterministically.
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


def freeze_json_value(value: object) -> FrozenJsonValue:
    """Detach and recursively freeze a validated JSON tree."""
    if isinstance(value, FrozenJsonObject):
        return value
    if isinstance(value, Mapping):
        return FrozenJsonObject(value)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json_value(item) for item in value)
    return cast(None | bool | int | float | str, value)


def thaw_json_value(value: object) -> JsonValue:
    """Return a detached, serialization-ready JSON tree."""
    if isinstance(value, Mapping):
        return {key: thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json_value(item) for item in value]
    return cast(JsonValue, value)


class FrozenJsonObject(Mapping[str, FrozenJsonValue]):
    """Deeply immutable JSON object that remains copyable and picklable."""

    __slots__ = ("_items",)

    def __init__(self, items: Mapping[str, object]) -> None:
        self._items = MappingProxyType(
            {key: freeze_json_value(item) for key, item in items.items()}
        )

    def __getitem__(self, key: str) -> FrozenJsonValue:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"FrozenJsonObject({dict(self._items)!r})"

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        return self

    def __reduce__(self) -> tuple[type["FrozenJsonObject"], tuple[dict[str, FrozenJsonValue]]]:
        return (FrozenJsonObject, (dict(self._items),))

    def to_dict(self) -> dict[str, JsonValue]:
        return {key: thaw_json_value(item) for key, item in self.items()}

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        # Direct use is the EvidenceRecord field. Scenario embeds the same runtime
        # class through its own Annotated Mapping because its document depth differs.
        def as_json(value: object) -> FrozenJsonObject:
            if not isinstance(value, Mapping):
                raise PydanticCustomError("dict_type", "Input should be a valid dictionary")
            try:
                return validate_and_freeze_json_object(value, document_depth=3)
            except (TypeError, ValueError) as exc:
                raise PydanticCustomError(
                    "INVALID_JSON_VALUE", "{problem}", {"problem": str(exc)}
                ) from exc

        json_object_schema = handler.generate_schema(dict[str, JsonValue])
        return core_schema.no_info_plain_validator_function(
            as_json,
            json_schema_input_schema=json_object_schema,
            serialization=core_schema.plain_serializer_function_ser_schema(
                cls.to_dict, return_schema=json_object_schema
            ),
        )


def validate_and_freeze_json_object(
    value: object, *, document_depth: int, reject_raw_tuples: bool = True
) -> FrozenJsonObject:
    """Validate an object at its enclosing document position, then freeze it.

    The depth budget starts at the artifact root, not at each independently
    validated field. This keeps a model valid when it is embedded in its declared
    wire envelope.
    """
    raw: object = value.to_dict() if isinstance(value, FrozenJsonObject) else value
    problem = find_raw_tuple_problem(raw) if reject_raw_tuples else None
    problem = problem or find_json_value_problem(raw, document_depth)
    if problem is not None:
        raise ValueError(problem)
    if not isinstance(raw, dict):
        raise TypeError("expected a JSON object")
    return FrozenJsonObject(cast(dict[str, JsonValue], raw))
