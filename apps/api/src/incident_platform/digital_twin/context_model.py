"""Fields for a saved Digital Twin result. Check the source and permissions separately."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.contracts.artifact_references import ArtifactHash, MapReference
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.map_check_codes import DT_IDENTITY_MISMATCH
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.map_model import Entity, Relation
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    IdSet,
    LocationResult,
    MapAgeLimit,
    MapReadIssue,
    PositiveInt,
    QueryKind,
    QueryValue,
    RelationSet,
    SourceAge,
    UInt,
)
from incident_platform.state.binding import StateBinding

DT_CONTEXT_SCHEMA_ID = "dt_context"
DT_ACCESS_SCOPE_HASH_FIELDS = "map_access_scope"


class StateMapQuery(QueryValue):
    query_id: StableId
    state: StateBinding
    map_ref: MapReference
    kind: QueryKind
    target_entity_id: StableId


class ContextQuery(StateMapQuery):
    relation_types: Annotated[RelationSet, Field(min_length=1)]
    selected_attribute_ids: IdSet
    max_depth: UInt
    max_nodes: PositiveInt
    as_of: UtcTimestamp
    map_age_limit: MapAgeLimit

    @model_validator(mode="after")
    def _graph_query_shape(self) -> Self:
        # This checks the request fields. The service checks sources and access.
        self.to_graph_query()
        return self

    def to_graph_query(self) -> GraphQuery:
        """Build a graph search from the context request fields."""
        return GraphQuery.model_validate(
            {
                "query_id": self.query_id,
                "map_ref": {
                    "map_id": self.map_ref.map_id,
                    "map_revision": self.map_ref.map_revision,
                    **self.map_ref.artifact_hash.model_dump(),
                },
                "kind": self.kind,
                "target_entity_id": self.target_entity_id,
                "relation_types": self.relation_types,
                "selected_attribute_ids": self.selected_attribute_ids,
                "max_depth": self.max_depth,
                "max_nodes": self.max_nodes,
                "as_of": self.as_of,
                "map_age_limit": self.map_age_limit,
            }
        )


class PermissionIdentity(QueryValue):
    caller_id: StableId
    decision_id: StableId
    policy_id: StableId
    scope_id: StableId
    scope_hash: ArtifactHash

    @model_validator(mode="after")
    def _check_query_scope(self) -> Self:
        if self.scope_hash.hash_fields != DT_ACCESS_SCOPE_HASH_FIELDS:
            raise_violations(
                [
                    ContractViolation(
                        DT_IDENTITY_MISMATCH,
                        ("scope_hash", "hash_fields"),
                        "permission identity needs the exact fields that define access",
                    )
                ]
            )
        return self


class AccessScopeHashInput(QueryValue):
    """In-process hash input, not another independently serialized schema family."""

    allowed_query: StateMapQuery
    permitted_entity_ids: IdSet
    permitted_relation_ids: IdSet
    permitted_relation_types: RelationSet
    permitted_attribute_ids: IdSet
    scope_complete: StrictBool


class TrustedAccessContext(AccessScopeHashInput):
    """The contract's inspection shape; its name and hash cannot authorize itself."""

    identity: PermissionIdentity


class DtContext(QueryValue):
    schema_id: Literal["dt_context"]
    context_id: StableId
    query: ContextQuery
    permission: PermissionIdentity
    scope_complete: StrictBool
    retrieved_at: UtcTimestamp
    map_data_as_of: UtcTimestamp
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]
    location: LocationResult
    issues: Annotated[tuple[MapReadIssue, ...], AfterValidator(reject_duplicates)]
    source_age: SourceAge
    resolution_status: Literal["resolved", "unresolved", "ambiguous", "stale"]

    @model_validator(mode="after")
    def _internal_consistency(self) -> Self:
        from incident_platform.digital_twin.context_checks import context_violations

        raise_violations(context_violations(self))
        return self
