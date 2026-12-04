"""Check the saved Digital Twin result and its identity."""

from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError
from pydantic_core import PydanticCustomError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import (
    DT_CONTEXT_HASH_FIELDS_ID,
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    ArtifactHash,
)
from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    JSON_ENCODING_FAILED,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.map_check_codes import DT_IDENTITY_MISMATCH
from incident_platform.contracts.strict_json import (
    JSON_TOO_DEEP,
    MAX_JSON_DEPTH,
    find_json_value_problem,
    strict_json_loads,
)
from incident_platform.digital_twin._source_fields import _model_fields_without_metadata
from incident_platform.digital_twin.context_model import (
    DT_ACCESS_SCOPE_HASH_FIELDS,
    DT_CONTEXT_SCHEMA_ID,
    AccessScopeHashInput,
    ContextQuery,
    DtContext,
    TrustedAccessContext,
)

_CONTEXT_SET_PATHS = frozenset(
    {
        ("entities",),
        ("relations",),
        ("issues",),
        ("issues", "*", "candidate_entity_ids"),
        ("query", "relation_types"),
        ("query", "selected_attribute_ids"),
    }
)
_SCOPE_SET_PATHS = frozenset(
    {
        ("permitted_entity_ids",),
        ("permitted_relation_ids",),
        ("permitted_relation_types",),
        ("permitted_attribute_ids",),
    }
)


class DtContextValidationError(ArtifactRejectedError):
    """A structured inspection rejection; no external source is consulted."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"Digital Twin result has {len(violations)} issue(s).")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": DT_CONTEXT_SCHEMA_ID,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_context_query(value: object) -> ContextQuery:
    """Check the fields used to request Digital Twin context."""
    return _parse_model(value, ContextQuery)


def parse_access_scope_hash_input(value: object) -> AccessScopeHashInput:
    """Check the fields used to calculate the access hash."""
    return _parse_model(value, AccessScopeHashInput)


def parse_trusted_access_context(value: object) -> TrustedAccessContext:
    """Check the fields and access hash. The app checks permission separately."""
    result = _parse_model(value, TrustedAccessContext)
    expected = hash_access_scope(result)
    if expected != result.identity.scope_hash:
        raise DtContextValidationError(
            (
                ContractViolation(
                    DT_IDENTITY_MISMATCH,
                    ("identity", "scope_hash"),
                    "The access hash does not match the access fields.",
                ),
            )
        )
    return result


def parse_dt_context(value: object) -> DtContext:
    """Check the context format and whether its fields agree."""
    document = _inspection_document(value)
    return _validate_model(document, DtContext)


def load_dt_context_json(raw: str | bytes) -> DtContext:
    return parse_dt_context(strict_json_loads(raw))


def dump_dt_context(context: DtContext) -> dict[str, JsonValue]:
    """Check the original values before writing the context as JSON."""
    if not isinstance(context, DtContext):
        raise TypeError("dump_dt_context needs a DtContext")
    return cast(dict[str, JsonValue], parse_dt_context(context).model_dump(mode="json"))


def dt_context_json_bytes(context: DtContext) -> bytes:
    return _encode_checked_json(dump_dt_context(context), _CONTEXT_SET_PATHS)


def hash_dt_context(context: DtContext) -> ArtifactHash:
    return _hash(dt_context_json_bytes(context), DT_CONTEXT_HASH_FIELDS_ID)


def access_scope_json_bytes(scope: AccessScopeHashInput) -> bytes:
    """Write the six access fields used for the hash.

    Check the whole input first. The hash uses the access fields, while permission
    is checked separately.
    """
    if isinstance(scope, TrustedAccessContext):
        checked = _parse_model(scope, TrustedAccessContext)
        full = checked.model_dump(mode="json")
        document = {name: full[name] for name in AccessScopeHashInput.model_fields}
    else:
        document = _parse_model(scope, AccessScopeHashInput).model_dump(mode="json")
    return _encode_checked_json(cast(dict[str, JsonValue], document), _SCOPE_SET_PATHS)


def hash_access_scope(scope: AccessScopeHashInput) -> ArtifactHash:
    return _hash(access_scope_json_bytes(scope), DT_ACCESS_SCOPE_HASH_FIELDS)


def _hash(value: bytes, hash_fields: str) -> ArtifactHash:
    return ArtifactHash(
        value=hash_bytes(value),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=hash_fields,
    )


def _parse_model[T: BaseModel](value: object, model: type[T]) -> T:
    return _validate_model(_inspection_document(value), model)


def _validate_model[T: BaseModel](document: Mapping[str, object], model: type[T]) -> T:
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        raise DtContextValidationError(tuple(violations_from_pydantic(exc))) from exc


def _inspection_document(value: object) -> dict[str, object]:
    document = _copy_source_value(value, (), set(), 1)
    if not isinstance(document, dict):
        raise DtContextValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected an object"),)
        )
    problem = find_json_value_problem(document)
    if problem is not None:
        raise DtContextValidationError((ContractViolation(INVALID_JSON_VALUE, (), problem),))
    return document


def _copy_source_value(
    value: object,
    loc: tuple[str | int, ...],
    ancestors: set[int],
    depth: int,
) -> object:
    """Copy the fields of the context and the records it contains."""
    if not isinstance(value, (BaseModel, Mapping, tuple, list)):
        return value
    if depth > MAX_JSON_DEPTH:
        raise DtContextValidationError(
            (ContractViolation(JSON_TOO_DEEP, loc, "context nesting exceeds JSON depth"),)
        )
    identity = id(value)
    if identity in ancestors:
        raise DtContextValidationError(
            (ContractViolation(INVALID_JSON_VALUE, loc, "context contains a container cycle"),)
        )
    ancestors.add(identity)
    try:
        if isinstance(value, BaseModel):
            try:
                fields = _model_fields_without_metadata(value)
            except PydanticCustomError as exc:
                raise DtContextValidationError(
                    (ContractViolation(exc.type, loc, exc.message()),)
                ) from exc
            return {
                name: _copy_source_value(child, loc + (name,), ancestors, depth + 1)
                for name, child in fields.items()
            }
        if isinstance(value, Mapping):
            if any(type(name) is not str for name in value):
                raise DtContextValidationError(
                    (ContractViolation(INVALID_JSON_VALUE, loc, "object keys must be strings"),)
                )
            return {
                name: _copy_source_value(child, loc + (name,), ancestors, depth + 1)
                for name, child in value.items()
            }
        return [
            _copy_source_value(child, loc + (index,), ancestors, depth + 1)
            for index, child in enumerate(value)
        ]
    finally:
        ancestors.remove(identity)


def _encode_checked_json(document: dict[str, JsonValue], sets: frozenset[tuple[str, ...]]) -> bytes:
    try:
        return write_stable_json(_normalize(document, sets))
    except JsonEncodingError as exc:
        raise DtContextValidationError(
            (
                ContractViolation(
                    JSON_ENCODING_FAILED, (), "Could not write the checked map context as stable JSON."
                ),
            )
        ) from exc


def _normalize(
    value: JsonValue, sets: frozenset[tuple[str, ...]], path: tuple[str, ...] = ()
) -> JsonValue:
    if isinstance(value, dict):
        return {name: _normalize(child, sets, path + (name,)) for name, child in value.items()}
    if isinstance(value, list):
        members = [_normalize(child, sets, path + ("*",)) for child in value]
        if path in sets:
            encoded = sorted((write_stable_json(child), index) for index, child in enumerate(members))
            if any(encoded[index - 1][0] == encoded[index][0] for index in range(1, len(encoded))):
                raise DtContextValidationError(
                    (
                        ContractViolation(
                            DUPLICATE_SET_ELEMENT,
                            path,
                            "Two items in this set have the same JSON bytes.",
                        ),
                    )
                )
            return [members[index] for _, index in encoded]
        return members
    return value
