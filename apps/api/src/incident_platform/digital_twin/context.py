"""Strict DT context inspection and identity, never source/policy authentication."""

from collections.abc import Mapping
from hashlib import sha256
from typing import cast

import rfc8785
from pydantic import BaseModel, JsonValue, ValidationError
from pydantic_core import PydanticCustomError

from incident_platform.contracts.artifact_references import ArtifactHash
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import (
    MAX_JSON_DEPTH,
    find_json_value_problem,
    strict_json_loads,
)
from incident_platform.digital_twin._validation import _model_fields_without_metadata
from incident_platform.digital_twin.context_model import (
    DT_ACCESS_SCOPE_PROJECTION_ID,
    DT_CONTEXT_PROJECTION_ID,
    DT_CONTEXT_SCHEMA_ID,
    SUPPORTED_DT_CONTEXT_VERSIONS,
    AccessScopeProjection,
    ContextQuery,
    DtContext,
    TrustedAccessContext,
)

_CONTEXT_SET_PATHS = frozenset(
    {
        ("entities",),
        ("relations",),
        ("diagnostics",),
        ("diagnostics", "*", "candidate_entity_ids"),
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
        super().__init__(f"{len(violations)} DT context inspection violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": DT_CONTEXT_SCHEMA_ID,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_context_query(value: object) -> ContextQuery:
    """Inspect an in-process query; not an independently serialized artifact."""
    return _parse_model(value, ContextQuery)


def parse_access_scope_projection(value: object) -> AccessScopeProjection:
    """Inspect only the explicit hash input, without inventing an identity/digest."""
    return _parse_model(value, AccessScopeProjection)


def parse_trusted_access_context(value: object) -> TrustedAccessContext:
    """Check shape and scope-hash integrity; this does not verify a grant/policy."""
    result = _parse_model(value, TrustedAccessContext)
    expected = hash_access_scope(result)
    if expected != result.identity.scope_hash:
        raise DtContextValidationError(
            (
                ContractViolation(
                    "DT_IDENTITY_MISMATCH",
                    ("identity", "scope_hash"),
                    "scope hash does not match the complete declared scope projection",
                ),
            )
        )
    return result


def parse_dt_context(value: object) -> DtContext:
    """Inspect exact context shape/internal consistency, never retained-source truth."""
    if isinstance(value, Mapping):
        check_envelope(value, DT_CONTEXT_SCHEMA_ID, SUPPORTED_DT_CONTEXT_VERSIONS)
    document = _inspection_document(value)
    check_envelope(document, DT_CONTEXT_SCHEMA_ID, SUPPORTED_DT_CONTEXT_VERSIONS)
    return _validate_model(document, DtContext)


def load_dt_context_json(raw: str | bytes) -> DtContext:
    return parse_dt_context(strict_json_loads(raw))


def dump_dt_context(context: DtContext) -> dict[str, JsonValue]:
    """Inspect original nested attributes before schema-directed serialization."""
    if not isinstance(context, DtContext):
        raise TypeError("dump_dt_context needs a DtContext")
    return cast(dict[str, JsonValue], parse_dt_context(context).model_dump(mode="json"))


def canonical_dt_context_bytes(context: DtContext) -> bytes:
    return _canonical(dump_dt_context(context), _CONTEXT_SET_PATHS)


def hash_dt_context(context: DtContext) -> ArtifactHash:
    return _hash(canonical_dt_context_bytes(context), DT_CONTEXT_PROJECTION_ID)


def canonical_access_scope_bytes(scope: AccessScopeProjection) -> bytes:
    """Hash the six declared fields, excluding permission identity by definition.

    A complete access record is fully shape-checked before selecting its approved
    projection. Hashing does not verify its claimed digest or grant provenance.
    """
    if isinstance(scope, TrustedAccessContext):
        checked = _parse_model(scope, TrustedAccessContext)
        full = checked.model_dump(mode="json")
        document = {name: full[name] for name in AccessScopeProjection.model_fields}
    else:
        document = _parse_model(scope, AccessScopeProjection).model_dump(mode="json")
    return _canonical(cast(dict[str, JsonValue], document), _SCOPE_SET_PATHS)


def hash_access_scope(scope: AccessScopeProjection) -> ArtifactHash:
    return _hash(canonical_access_scope_bytes(scope), DT_ACCESS_SCOPE_PROJECTION_ID)


def _hash(value: bytes, projection_id: str) -> ArtifactHash:
    return ArtifactHash(
        value=sha256(value).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id=projection_id,
    )


def _parse_model[T: BaseModel](value: object, model: type[T]) -> T:
    return _validate_model(_inspection_document(value), model)


def _validate_model[T: BaseModel](document: Mapping[str, object], model: type[T]) -> T:
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        raise DtContextValidationError(tuple(violations_from_pydantic(exc))) from exc


def _inspection_document(value: object) -> dict[str, object]:
    document = _snapshot_context_value(value, (), set(), 1)
    if not isinstance(document, dict):
        raise DtContextValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected an object"),)
        )
    problem = find_json_value_problem(document)
    if problem is not None:
        raise DtContextValidationError((ContractViolation("INVALID_JSON_VALUE", (), problem),))
    return document


def _snapshot_context_value(
    value: object,
    loc: tuple[str | int, ...],
    ancestors: set[int],
    depth: int,
) -> object:
    """Context-only original-value walk, including shared neutral/State models."""
    if not isinstance(value, (BaseModel, Mapping, tuple, list)):
        return value
    if depth > MAX_JSON_DEPTH:
        raise DtContextValidationError(
            (ContractViolation("JSON_TOO_DEEP", loc, "context nesting exceeds JSON depth"),)
        )
    identity = id(value)
    if identity in ancestors:
        raise DtContextValidationError(
            (ContractViolation("INVALID_JSON_VALUE", loc, "context contains a container cycle"),)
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
                name: _snapshot_context_value(child, loc + (name,), ancestors, depth + 1)
                for name, child in fields.items()
            }
        if isinstance(value, Mapping):
            if any(type(name) is not str for name in value):
                raise DtContextValidationError(
                    (ContractViolation("INVALID_JSON_VALUE", loc, "object keys must be strings"),)
                )
            return {
                name: _snapshot_context_value(child, loc + (name,), ancestors, depth + 1)
                for name, child in value.items()
            }
        return [
            _snapshot_context_value(child, loc + (index,), ancestors, depth + 1)
            for index, child in enumerate(value)
        ]
    finally:
        ancestors.remove(identity)


def _canonical(document: dict[str, JsonValue], sets: frozenset[tuple[str, ...]]) -> bytes:
    try:
        return rfc8785.dumps(_normalize(document, sets))
    except rfc8785.CanonicalizationError as exc:
        raise DtContextValidationError(
            (
                ContractViolation(
                    "CANONICALIZATION_FAILED", (), "cannot canonicalize inspected context"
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
            encoded = sorted((rfc8785.dumps(child), index) for index, child in enumerate(members))
            if any(encoded[index - 1][0] == encoded[index][0] for index in range(1, len(encoded))):
                raise DtContextValidationError(
                    (
                        ContractViolation(
                            "DUPLICATE_SET_ELEMENT",
                            path,
                            "declared set has duplicate canonical members",
                        ),
                    )
                )
            return [members[index] for _, index in encoded]
        return members
    return value
