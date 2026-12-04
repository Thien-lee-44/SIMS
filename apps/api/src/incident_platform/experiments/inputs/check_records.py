"""Copy model fields and nested values before checking a saved run.

Keep unset fields unset and missing fields missing. Include extra fields
declared on a subclass, even when they use a default or Field(exclude=True).
The reader checks the copied values before a serializer can hide a field.
"""

from collections.abc import Mapping
from types import UnionType
from typing import Union, cast, get_args, get_origin

from pydantic import BaseModel

from incident_platform.contracts.errors import INVALID_JSON_VALUE, ContractViolation
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH
from incident_platform.experiments.storage.run_records import ExperimentRecordError


def copy_model_fields(
    model: BaseModel, schema_id: str, expected_model: type[BaseModel]
) -> dict[str, object]:
    if not isinstance(model, BaseModel):
        raise ExperimentRecordError(
            schema_id, (ContractViolation("NOT_A_MODEL", (), "expected a contract model"),)
        )
    try:
        return cast(dict[str, object], _copy_value_tree(model, expected_model, (), set(), 1, schema_id))
    except (AttributeError, RecursionError, TypeError, ValueError) as exc:
        raise ExperimentRecordError(
            schema_id,
            (ContractViolation(INVALID_JSON_VALUE, (), "the model fields could not be copied"),),
        ) from exc


def _registered_model(annotation: object, model: BaseModel) -> type[BaseModel] | None:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        for member in get_args(annotation):
            candidate = _registered_model(member, model)
            if candidate is not None and isinstance(model, candidate):
                return candidate
    return None


def _metadata(model: BaseModel, loc: tuple[str | int, ...], schema_id: str) -> set[str]:
    fields = type(model).model_fields
    stored = vars(model)
    present = model.model_fields_set
    extra = model.model_extra
    private = model.__pydantic_private__
    if type(stored) is not dict or any(type(name) is not str for name in stored):
        raise ExperimentRecordError(
            schema_id,
            (ContractViolation(INVALID_JSON_VALUE, (*loc, "__dict__"), "invalid model storage"),),
        )
    violations = [
        ContractViolation("extra_forbidden", (*loc, name), "attribute outside schema")
        for name in stored
        if name not in fields
    ]
    available = set(stored)
    if type(extra) is dict:
        available.update(key for key in extra if type(key) is str)
    if type(present) is not set or any(
        type(name) is not str or name not in available for name in present
    ):
        violations.append(
            ContractViolation(
                INVALID_JSON_VALUE,
                (*loc, "__pydantic_fields_set__"),
                "invalid model presence metadata",
            )
        )
    for name, value in (("__pydantic_extra__", extra), ("__pydantic_private__", private)):
        if value is not None and (
            type(value) is not dict or any(type(key) is not str for key in value)
        ):
            violations.append(
                ContractViolation(
                    INVALID_JSON_VALUE, (*loc, name), "invalid model attribute metadata"
                )
            )
        elif type(value) is dict:
            allowed = type(model).__private_attributes__ if name == "__pydantic_private__" else {}
            violations.extend(
                ContractViolation(
                    "extra_forbidden",
                    (*loc, key) if name == "__pydantic_extra__" else (*loc, name, key),
                    "attribute outside schema",
                )
                for key in value
                if key not in allowed
            )
    if violations:
        raise ExperimentRecordError(schema_id, tuple(violations))
    return present


def _registered_presence(
    model: BaseModel,
    expected: type[BaseModel],
    present: set[str],
    loc: tuple[str | int, ...],
    schema_id: str,
) -> None:
    stored = vars(model)
    violations: list[ContractViolation] = []
    for name, field in expected.model_fields.items():
        if name not in stored:
            violations.append(
                ContractViolation(
                    "missing" if field.is_required() else INVALID_JSON_VALUE,
                    (*loc, name),
                    "registered source attribute is missing",
                )
            )
        elif name not in present and (
            field.is_required()
            or field.default_factory is not None
            or stored[name] is not field.default
        ):
            # The reachable registered defaults are None (quality/seed_policy).
            # Never execute factories or trust defaults declared by a subclass.
            violations.append(
                ContractViolation(
                    INVALID_JSON_VALUE, (*loc, name), "stored value conflicts with unset metadata"
                )
            )
    if violations:
        raise ExperimentRecordError(schema_id, tuple(violations))


def _copy_value_tree(
    value: object,
    annotation: object,
    loc: tuple[str | int, ...],
    active: set[int],
    depth: int,
    schema_id: str,
) -> object:
    if not isinstance(value, (BaseModel, Mapping, list, tuple)):
        return value
    if depth > MAX_JSON_DEPTH or id(value) in active:
        raise ValueError("cyclic or overdeep model tree")
    active.add(id(value))
    try:
        if isinstance(value, BaseModel):
            present = _metadata(value, loc, schema_id)
            expected = _registered_model(annotation, value)
            # A model in a JSON/scalar field must remain its original invalid type
            # for the domain reader, rather than be coerced into a JSON object.
            if expected is None:
                return value
            _registered_presence(value, expected, present, loc, schema_id)
            fields = expected.model_fields
            return {
                name: _copy_value_tree(
                    item,
                    fields[name].annotation if name in fields else None,
                    (*loc, name),
                    active,
                    depth + 1,
                    schema_id,
                )
                for name, item in vars(value).items()
                if name in present or name not in fields
            }
        args = get_args(annotation)
        if isinstance(value, Mapping):
            item_type = (
                args[1] if get_origin(annotation) in (dict, Mapping) and len(args) == 2 else None
            )
            return {
                key: _copy_value_tree(
                    item,
                    item_type,
                    (*loc, key if isinstance(key, str) else "<invalid-key>"),
                    active,
                    depth + 1,
                    schema_id,
                )
                for key, item in value.items()
            }
        item_type = args[0] if get_origin(annotation) in (list, tuple) and args else None
        copied = [
            _copy_value_tree(item, item_type, (*loc, index), active, depth + 1, schema_id)
            for index, item in enumerate(value)
        ]
        return tuple(copied) if isinstance(value, tuple) else copied
    finally:
        active.remove(id(value))
