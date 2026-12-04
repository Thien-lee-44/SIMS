"""Describe a Digital Twin map with dated entities, links and source records."""

import math
from collections import deque
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self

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

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    CONTAINMENT_CYCLE,
    DUPLICATE_RELATION_ASSERTION,
    INVALID_DT_RELATION,
    MULTIPLE_CONTAINMENT_PARENTS,
)
from incident_platform.contracts.reply_check_codes import (
    DUPLICATE_COMPONENT_ID,
    INVALID_DT_REFERENCE,
)
from incident_platform.contracts.strict_json import (
    NON_FINITE_NUMBER,
    UNSAFE_INTEGER,
    is_safe_integer,
)
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin._source_fields import _model_fields_without_metadata

BUILDING_MAP_KIND = "building_map"

EntityKind = Literal["building", "area", "room", "asset", "device", "sensor"]
RelationKind = Literal["contains", "located_in", "depends_on", "connected_to"]
ENTITY_ROOM: Final = "room"
ENTITY_SENSOR: Final = "sensor"
RELATION_CONTAINS: Final = "contains"
RELATION_CONNECTED_TO: Final = "connected_to"
RELATION_DEPENDS_ON: Final = "depends_on"

LOCATION_KINDS = frozenset({"building", "area", ENTITY_ROOM})
_OPERATIONAL_KINDS = frozenset({"asset", "device", ENTITY_SENSOR})


class _MapValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def _detach_model(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        # Source identity and query decisions must use the same rejection guard;
        # metadata must never replace declared source facts during detachment.
        if isinstance(value, cls):
            return handler(_model_fields_without_metadata(value))
        return handler(value)


class SourceCitation(_MapValue):
    source_id: StableId
    source_revision: StableId
    record_ref: NonBlankText


SourceList = Annotated[tuple[SourceCitation, ...], Field(min_length=1)]


def _check_scalar(value: object) -> object:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise PydanticCustomError(NON_FINITE_NUMBER, "attribute number must be finite")
        if not is_safe_integer(value):
            raise PydanticCustomError(UNSAFE_INTEGER, "attribute number is outside ±(2^53−1)")
        return value
    if isinstance(value, str):
        return value
    raise PydanticCustomError(
        INVALID_JSON_VALUE, "expected boolean, nonblank text or safe number"
    )


Scalar = Annotated[
    StrictBool | StrictInt | StrictFloat | NonBlankText, BeforeValidator(_check_scalar)
]


class KnownAttribute(_MapValue):
    status: Literal["known"]
    value: Scalar


class UnknownAttribute(_MapValue):
    status: Literal["unknown"]
    reason: NonBlankText


Attribute = Annotated[KnownAttribute | UnknownAttribute, Field(discriminator="status")]


def _make_attributes_read_only(attributes: Mapping[str, Attribute]) -> Mapping[str, Attribute]:
    return MappingProxyType(dict(attributes))


def _dump_attributes(attributes: Mapping[str, Attribute]) -> dict[str, JsonValue]:
    return {key: value.model_dump(mode="json") for key, value in attributes.items()}


Attributes = Annotated[
    Mapping[StableId, Attribute],
    AfterValidator(_make_attributes_read_only),
    PlainSerializer(_dump_attributes),
]


class Entity(_MapValue):
    entity_id: StableId
    kind: EntityKind
    label: NonBlankText
    attributes: Attributes
    sources: SourceList


class Relation(_MapValue):
    relation_id: StableId
    kind: RelationKind
    from_entity_id: StableId
    to_entity_id: StableId
    sources: SourceList


class DigitalTwinMap(_MapValue):
    schema_id: Literal["building_map"]
    map_id: StableId
    map_revision: StableId
    data_as_of: UtcTimestamp
    sources: SourceList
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
                            DUPLICATE_COMPONENT_ID,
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
                            INVALID_DT_REFERENCE,
                            loc + (field,),
                            "The map points to a place or asset it does not list.",
                        )
                    )
            if source == target:
                violations.append(
                    ContractViolation(
                        INVALID_DT_RELATION,
                        loc,
                        "self-loops are forbidden for every relation kind",
                    )
                )
            ordered = sorted((source, target), key=write_stable_json)
            if relation.kind == RELATION_CONNECTED_TO and source != ordered[0]:
                violations.append(
                    ContractViolation(
                        INVALID_DT_RELATION,
                        loc,
                        "connected_to endpoints must already be in ascending JCS ID-byte order",
                    )
                )
            pair = (ordered[0], ordered[1]) if relation.kind == RELATION_CONNECTED_TO else (source, target)
            assertion = (relation.kind, *pair)
            if assertion in assertions:
                violations.append(
                    ContractViolation(
                        DUPLICATE_RELATION_ASSERTION,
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
                        INVALID_DT_RELATION,
                        loc,
                        "endpoint kinds are invalid for this relation kind",
                    )
                )
            if relation.kind == RELATION_CONTAINS and valid:
                if target in parents:
                    violations.append(
                        ContractViolation(
                            MULTIPLE_CONTAINMENT_PARENTS,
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
                        CONTAINMENT_CYCLE,
                        ("relations",),
                        "global containment must be acyclic",
                    )
                ]
            )
        return self


def _valid_relation_types(kind: RelationKind, source: EntityKind, target: EntityKind) -> bool:
    if kind == RELATION_CONTAINS:
        return source in {"building", "area"} and target in {"area", ENTITY_ROOM}
    if kind == "located_in":
        return source in _OPERATIONAL_KINDS and target in LOCATION_KINDS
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
    visit_queue = deque(identity for identity, count in incoming.items() if count == 0)
    visited = 0
    while visit_queue:
        source = visit_queue.popleft()
        visited += 1
        for target in children.get(source, ()):
            incoming[target] -= 1
            if incoming[target] == 0:
                visit_queue.append(target)
    return visited != len(entities)
