"""Internal graph-query values, not ContextQuery or a dt_context artifact."""

from typing import Annotated, Literal, Self

import rfc8785
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.contracts.text import NonBlankText
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin._validation import _model_fields_without_metadata
from incident_platform.digital_twin.model import Entity, Relation, RelationKind

UInt = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
PositiveInt = Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]


def _ordered_set[T: str](values: tuple[T, ...]) -> tuple[T, ...]:
    return tuple(sorted(reject_duplicates(values), key=rfc8785.dumps))


IdSet = Annotated[tuple[StableId, ...], AfterValidator(_ordered_set)]
RelationSet = Annotated[tuple[RelationKind, ...], AfterValidator(_ordered_set)]
QueryKind = Literal["location", "parents", "dependencies", "relations"]


class QueryValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="wrap")
    @classmethod
    def _detach(cls, value: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        if isinstance(value, cls):
            return handler(_model_fields_without_metadata(value))
        return handler(value)


class SnapshotIdentity(QueryValue):
    dt_snapshot_id: StableId
    dt_snapshot_version: StableId
    value: Annotated[StrictStr, StringConstraints(pattern="^[0-9a-f]{64}$")]
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["dt-snapshot-document-r1"]


class FreshnessPolicy(QueryValue):
    policy_id: StableId
    policy_version: StableId
    max_age_ms: UInt


class GraphQuery(QueryValue):
    query_id: StableId
    snapshot: SnapshotIdentity
    kind: QueryKind
    target_entity_id: StableId
    relation_types: Annotated[RelationSet, Field(min_length=1)]
    selected_attribute_ids: IdSet
    max_depth: UInt
    max_nodes: PositiveInt
    as_of: UtcTimestamp
    freshness_policy: FreshnessPolicy

    @model_validator(mode="after")
    def _query_shape(self) -> Self:
        expected = {
            "location": {"located_in", "contains"},
            "parents": {"contains"},
            "dependencies": {"depends_on"},
        }
        violations = []
        if self.kind in expected and set(self.relation_types) != expected[self.kind]:
            violations.append(
                ContractViolation(
                    "INVALID_DT_QUERY",
                    ("relation_types",),
                    "relation scope does not match query kind",
                )
            )
        if self.kind == "relations" and self.max_depth != 1:
            violations.append(
                ContractViolation(
                    "INVALID_DT_QUERY",
                    ("max_depth",),
                    "relations requires exactly one edge hop",
                )
            )
        raise_violations(violations)
        return self


class GraphScope(QueryValue):
    """Application-provider output; its shape is not proof of authorization."""

    bound_query: GraphQuery
    permitted_entity_ids: IdSet
    permitted_relation_ids: IdSet
    permitted_relation_types: RelationSet
    permitted_attribute_ids: IdSet
    scope_complete: StrictBool


class Freshness(QueryValue):
    status: Literal["fresh", "stale", "future"]
    age_ms: Annotated[StrictStr, StringConstraints(pattern=r"^-?(0|[1-9][0-9]*)[.][0-9]{3}$")]

    @model_validator(mode="after")
    def _not_negative_zero(self) -> Self:
        if self.age_ms == "-0.000":
            raise_violations(
                [
                    ContractViolation(
                        "DT_RESULT_MISMATCH",
                        ("age_ms",),
                        "exact negative zero is not canonical",
                    )
                ]
            )
        return self


class NotRequestedLocation(QueryValue):
    status: Literal["not_requested"]


class ResolvedLocation(QueryValue):
    status: Literal["resolved"]
    entity_id: StableId


class UnresolvedLocation(QueryValue):
    status: Literal["unresolved", "ambiguous"]


LocationResult = Annotated[
    NotRequestedLocation | ResolvedLocation | UnresolvedLocation, Field(discriminator="status")
]


class EntityDiagnostic(QueryValue):
    code: Literal["MISSING_TARGET", "MISSING_LOCATION"]
    message: NonBlankText
    entity_id: StableId


class AttributeDiagnostic(QueryValue):
    code: Literal["MISSING_ATTRIBUTE", "UNKNOWN_ATTRIBUTE"]
    message: NonBlankText
    entity_id: StableId
    attribute_id: StableId


class AmbiguousLocationDiagnostic(QueryValue):
    code: Literal["AMBIGUOUS_LOCATION"]
    message: NonBlankText
    entity_id: StableId
    candidate_entity_ids: Annotated[IdSet, Field(min_length=2)]


class BoundDiagnostic(QueryValue):
    code: Literal["PARTIAL_RESULT", "DEPTH_INSUFFICIENT"]
    message: NonBlankText
    limit: Literal["max_nodes", "max_depth"]


class SourceDiagnostic(QueryValue):
    code: Literal["STALE_SOURCE", "SOURCE_FROM_FUTURE", "SCOPE_INCOMPLETE"]
    message: NonBlankText


Diagnostic = Annotated[
    EntityDiagnostic
    | AttributeDiagnostic
    | AmbiguousLocationDiagnostic
    | BoundDiagnostic
    | SourceDiagnostic,
    Field(discriminator="code"),
]


class GraphSelection(QueryValue):
    """Computed scoped data, not authenticated SOP facts or serialized dt_context."""

    query: GraphQuery
    snapshot_data_as_of: UtcTimestamp
    scope_complete: StrictBool
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]
    location: LocationResult
    diagnostics: tuple[Diagnostic, ...]
    freshness: Freshness
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]
