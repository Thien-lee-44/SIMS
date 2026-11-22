"""Immutable source graph for ``dt_snapshot@1.0.0`` (ADR 0013)."""

import math
from collections import deque
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal, Self

import rfc8785
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    ModelWrapValidatorHandler,
    PlainSerializer,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import is_safe_integer
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin._validation import _model_fields_without_metadata

DT_SNAPSHOT_SCHEMA_ID = "dt_snapshot"
DT_SNAPSHOT_SCHEMA_VERSION = "1.0.0"
SUPPORTED_DT_SNAPSHOT_VERSIONS = frozenset({DT_SNAPSHOT_SCHEMA_VERSION})

EntityKind = Literal["building", "area", "room", "asset", "device", "sensor"]
RelationKind = Literal["contains", "located_in", "depends_on", "connected_to"]
_LOCATION_KINDS = frozenset({"building", "area", "room"})
_OPERATIONAL_KINDS = frozenset({"asset", "device", "sensor"})


class _FrozenSourceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def _detach_model(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        # Source identity and query decisions must use the same rejection guard;
        # metadata must never replace declared source facts during detachment.
        if isinstance(value, cls):
            return handler(_model_fields_without_metadata(value))
        return handler(value)


class SourceCitation(_FrozenSourceModel):
    source_id: StableId
    source_revision: StableId
    record_ref: NonBlankText


Provenance = Annotated[tuple[SourceCitation, ...], Field(min_length=1)]


def _check_scalar(value: object) -> object:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise PydanticCustomError("NON_FINITE_NUMBER", "attribute number must be finite")
        if not is_safe_integer(value):
            raise PydanticCustomError("UNSAFE_INTEGER", "attribute number is outside ±(2^53−1)")
        return value
    if isinstance(value, str):
        return value
    raise PydanticCustomError(
        "INVALID_JSON_VALUE", "expected boolean, nonblank text or safe number"
    )


Scalar = Annotated[
    StrictBool | StrictInt | StrictFloat | NonBlankText, BeforeValidator(_check_scalar)
]


class KnownAttribute(_FrozenSourceModel):
    status: Literal["known"]
    value: Scalar


class UnknownAttribute(_FrozenSourceModel):
    status: Literal["unknown"]
    reason: NonBlankText


Attribute = Annotated[KnownAttribute | UnknownAttribute, Field(discriminator="status")]


def _freeze_attributes(attributes: Mapping[str, Attribute]) -> Mapping[str, Attribute]:
    return MappingProxyType(dict(attributes))


def _dump_attributes(attributes: Mapping[str, Attribute]) -> dict[str, JsonValue]:
    return {key: value.model_dump(mode="json") for key, value in attributes.items()}


Attributes = Annotated[
    Mapping[StableId, Attribute],
    AfterValidator(_freeze_attributes),
    PlainSerializer(_dump_attributes),
]


class Entity(_FrozenSourceModel):
    entity_id: StableId
    kind: EntityKind
    label: NonBlankText
    attributes: Attributes
    provenance: Provenance


class Relation(_FrozenSourceModel):
    relation_id: StableId
    kind: RelationKind
    from_entity_id: StableId
    to_entity_id: StableId
    provenance: Provenance


class DtSnapshot(_FrozenSourceModel):
    schema_id: Literal["dt_snapshot"]
    schema_version: Literal["1.0.0"]
    dt_snapshot_id: StableId
    dt_snapshot_version: StableId
    data_as_of: UtcTimestamp
    provenance: Provenance
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        violations: list[ContractViolation] = []
        for field, identities in (
            ("entities", tuple(e.entity_id for e in self.entities)),
            ("relations", tuple(r.relation_id for r in self.relations)),
        ):
            seen: set[str] = set()
            for index, identity in enumerate(identities):
                if identity in seen:
                    violations.append(
                        ContractViolation(
                            "DUPLICATE_COMPONENT_ID",
                            (field, index),
                            "component ID must be unique within its typed namespace",
                        )
                    )
                seen.add(identity)
        raise_violations(violations)
        entities = {entity.entity_id: entity for entity in self.entities}
        assertions: set[tuple[str, str, str]] = set()
        parents: dict[str, str] = {}
        containment: list[tuple[str, str]] = []
        for index, relation in enumerate(self.relations):
            loc = ("relations", index)
            source, target = relation.from_entity_id, relation.to_entity_id
            for field, identity in (("from_entity_id", source), ("to_entity_id", target)):
                if identity not in entities:
                    violations.append(
                        ContractViolation(
                            "INVALID_DT_REFERENCE",
                            loc + (field,),
                            "relation endpoint does not resolve in this exact snapshot",
                        )
                    )
            if source == target:
                violations.append(
                    ContractViolation(
                        "INVALID_DT_RELATION",
                        loc,
                        "self-loops are forbidden for every relation kind",
                    )
                )
            ordered = sorted((source, target), key=rfc8785.dumps)
            if relation.kind == "connected_to" and source != ordered[0]:
                violations.append(
                    ContractViolation(
                        "INVALID_DT_RELATION",
                        loc,
                        "connected_to endpoints must already be in ascending JCS ID-byte order",
                    )
                )
            pair = (ordered[0], ordered[1]) if relation.kind == "connected_to" else (source, target)
            assertion = (relation.kind, *pair)
            if assertion in assertions:
                violations.append(
                    ContractViolation(
                        "DUPLICATE_RELATION_ASSERTION",
                        loc,
                        "relation kind and endpoints must define a unique source assertion",
                    )
                )
            assertions.add(assertion)
            if source not in entities or target not in entities:
                continue
            source_kind, target_kind = entities[source].kind, entities[target].kind
            valid = _valid_relation_types(relation.kind, source_kind, target_kind)
            if not valid:
                violations.append(
                    ContractViolation(
                        "INVALID_DT_RELATION",
                        loc,
                        "endpoint kinds are invalid for this relation kind",
                    )
                )
            if relation.kind == "contains" and valid:
                if target in parents:
                    violations.append(
                        ContractViolation(
                            "MULTIPLE_CONTAINMENT_PARENTS",
                            loc,
                            "an area or room has at most one incoming contains relation",
                        )
                    )
                parents[target] = source
                containment.append((source, target))
        # Structural rejection precedes cycle analysis; only a valid directed
        # containment forest participates. Dependency cycles are source assertions.
        raise_violations(violations)
        if _has_containment_cycle(entities, containment):
            raise_violations(
                [
                    ContractViolation(
                        "CONTAINMENT_CYCLE",
                        ("relations",),
                        "global containment must be acyclic",
                    )
                ]
            )
        return self


def _valid_relation_types(kind: RelationKind, source: EntityKind, target: EntityKind) -> bool:
    if kind == "contains":
        return source in {"building", "area"} and target in {"area", "room"}
    if kind == "located_in":
        return source in _OPERATIONAL_KINDS and target in _LOCATION_KINDS
    return source in _OPERATIONAL_KINDS and target in _OPERATIONAL_KINDS


def _has_containment_cycle(
    entities: Mapping[str, Entity], containment: list[tuple[str, str]]
) -> bool:
    """Kahn traversal avoids recursion on deeply nested authored graphs."""
    incoming = dict.fromkeys(entities, 0)
    children: dict[str, list[str]] = {}
    for source, target in containment:
        incoming[target] += 1
        children.setdefault(source, []).append(target)
    pending = deque(identity for identity, count in incoming.items() if count == 0)
    visited = 0
    while pending:
        source = pending.popleft()
        visited += 1
        for target in children.get(source, ()):
            incoming[target] -= 1
            if incoming[target] == 0:
                pending.append(target)
    return visited != len(entities)
