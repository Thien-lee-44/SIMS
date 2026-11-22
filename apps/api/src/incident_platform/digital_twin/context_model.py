"""Exact DT context inspection records; parsed claims confer no source or policy trust."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.contracts.artifact_references import ArtifactHash, DtSnapshotRef
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.model import Entity, Relation
from incident_platform.digital_twin.query_model import (
    Diagnostic,
    Freshness,
    FreshnessPolicy,
    GraphQuery,
    IdSet,
    LocationResult,
    PositiveInt,
    QueryKind,
    QueryValue,
    RelationSet,
    UInt,
)
from incident_platform.state.binding import StateBinding

DT_CONTEXT_SCHEMA_ID = "dt_context"
DT_CONTEXT_SCHEMA_VERSION = "1.0.0"
SUPPORTED_DT_CONTEXT_VERSIONS = frozenset({DT_CONTEXT_SCHEMA_VERSION})
DT_CONTEXT_PROJECTION_ID = "dt-context-document-r1"
DT_ACCESS_SCOPE_PROJECTION_ID = "dt-access-scope-r1"


class BoundQuery(QueryValue):
    query_id: StableId
    state: StateBinding
    snapshot: DtSnapshotRef
    kind: QueryKind
    target_entity_id: StableId


class ContextQuery(BoundQuery):
    relation_types: Annotated[RelationSet, Field(min_length=1)]
    selected_attribute_ids: IdSet
    max_depth: UInt
    max_nodes: PositiveInt
    as_of: UtcTimestamp
    freshness_policy: FreshnessPolicy

    @model_validator(mode="after")
    def _graph_query_shape(self) -> Self:
        # Reuse the approved internal query grammar without inferring retained
        # source identity, State integrity or permission from these wire claims.
        self.to_graph_query()
        return self

    def to_graph_query(self) -> GraphQuery:
        """Project query claims for the pure core; no State/source verification."""
        return GraphQuery.model_validate(
            {
                "query_id": self.query_id,
                "snapshot": {
                    "dt_snapshot_id": self.snapshot.dt_snapshot_id,
                    "dt_snapshot_version": self.snapshot.dt_snapshot_version,
                    **self.snapshot.artifact_hash.model_dump(),
                },
                "kind": self.kind,
                "target_entity_id": self.target_entity_id,
                "relation_types": self.relation_types,
                "selected_attribute_ids": self.selected_attribute_ids,
                "max_depth": self.max_depth,
                "max_nodes": self.max_nodes,
                "as_of": self.as_of,
                "freshness_policy": self.freshness_policy,
            }
        )


class PermissionIdentity(QueryValue):
    caller_id: StableId
    decision_id: StableId
    policy_id: StableId
    policy_version: StableId
    scope_id: StableId
    scope_version: StableId
    scope_hash: ArtifactHash

    @model_validator(mode="after")
    def _scope_projection(self) -> Self:
        if self.scope_hash.projection_id != DT_ACCESS_SCOPE_PROJECTION_ID:
            raise_violations(
                [
                    ContractViolation(
                        "DT_IDENTITY_MISMATCH",
                        ("scope_hash", "projection_id"),
                        "permission identity needs the exact access-scope projection",
                    )
                ]
            )
        return self


class AccessScopeProjection(QueryValue):
    """In-process hash input, not another independently serialized schema family."""

    bound_query: BoundQuery
    permitted_entity_ids: IdSet
    permitted_relation_ids: IdSet
    permitted_relation_types: RelationSet
    permitted_attribute_ids: IdSet
    scope_complete: StrictBool


class TrustedAccessContext(AccessScopeProjection):
    """The contract's inspection shape; its name and hash cannot authorize itself."""

    identity: PermissionIdentity


class DtContext(QueryValue):
    schema_id: Literal["dt_context"]
    schema_version: Literal["1.0.0"]
    context_id: StableId
    query: ContextQuery
    permission: PermissionIdentity
    scope_complete: StrictBool
    retrieved_at: UtcTimestamp
    snapshot_data_as_of: UtcTimestamp
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]
    location: LocationResult
    diagnostics: Annotated[tuple[Diagnostic, ...], AfterValidator(reject_duplicates)]
    freshness: Freshness
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]

    @model_validator(mode="after")
    def _internal_consistency(self) -> Self:
        from incident_platform.digital_twin.context_invariants import context_violations

        raise_violations(context_violations(self))
        return self
