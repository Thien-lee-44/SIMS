"""Find Digital Twin entities and links within the allowed scope and search limits."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Literal, Protocol

from pydantic import ValidationError

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    DEPTH_INSUFFICIENT,
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    INVALID_DT_QUERY,
    MAP_PARTIAL_RESULT,
    MISSING_ATTRIBUTE,
    MISSING_TARGET,
    SCOPE_INCOMPLETE,
    SOURCE_FROM_FUTURE,
    STALE_SOURCE,
    UNKNOWN_ATTRIBUTE,
    UNTRUSTED_DT_PERMISSION,
)
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.graph_search import find_location, walk_graph
from incident_platform.digital_twin.map_hash import _hash_checked_map
from incident_platform.digital_twin.map_io import _check_dt_map
from incident_platform.digital_twin.map_model import (
    LOCATION_KINDS,
    DigitalTwinMap,
    Entity,
    Relation,
    UnknownAttribute,
)
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    MapAttributeIssue,
    MapIdentity,
    MapReadIssue,
    MapReadLimit,
    MapSourceIssue,
    MissingMapEntity,
    SourceAge,
)
from incident_platform.digital_twin.result_status import (
    MAP_AMBIGUOUS,
    MAP_RESOLVED,
    MAP_STALE,
    MAP_UNRESOLVED,
)


class GraphQueryError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} Digital Twin graph-query violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"schema_id": "dt_context", "violations": [v.to_dict() for v in self.violations]}


class GraphScopeProvider(Protocol):
    """Return the part of the graph the app allows the query to read.

    Check the exact query and report whether the allowed part is complete. Return
    None when there is no checked access. Let failures reach the caller.
    """

    def scope_for(self, query: GraphQuery) -> GraphScope | None: ...


@dataclass(frozen=True, slots=True)
class PermittedGraph:
    """A checked query with the data it can search."""

    query: GraphQuery
    map_data_as_of: UtcTimestamp
    scope_complete: bool
    _entities: Mapping[str, Entity]
    _relations: tuple[Relation, ...]


def get_map_identity(source_map: DigitalTwinMap) -> MapIdentity:
    """Check the map and return its ID, revision and hash."""
    return _get_checked_map_identity(_check_dt_map(source_map))


def _get_checked_map_identity(source_map: DigitalTwinMap) -> MapIdentity:
    return MapIdentity(
        map_id=source_map.map_id,
        map_revision=source_map.map_revision,
        **asdict(_hash_checked_map(source_map)),
    )


def select_graph(
    building_map: DigitalTwinMap, query: GraphQuery, *, scope_provider: GraphScopeProvider
) -> GraphSelection:
    """Check the supplied map and return only the permitted results within the limits."""
    return search_graph(build_permitted_graph(building_map, query, scope_provider=scope_provider))


def build_permitted_graph(
    building_map: DigitalTwinMap, query: GraphQuery, *, scope_provider: GraphScopeProvider
) -> PermittedGraph:
    """Check the source and permission before exposing anything to the search."""
    return _build_permitted_graph(_check_dt_map(building_map), query, scope_provider=scope_provider)


def _select_checked_graph(
    source_map: DigitalTwinMap, query: GraphQuery, *, scope_provider: GraphScopeProvider
) -> GraphSelection:
    """Use the caller's checked map for the hash and the search."""
    return search_graph(_build_permitted_graph(source_map, query, scope_provider=scope_provider))


def _build_permitted_graph(
    source_map: DigitalTwinMap, query: GraphQuery, *, scope_provider: GraphScopeProvider
) -> PermittedGraph:
    try:
        request = GraphQuery.model_validate(query)
        identity = _get_checked_map_identity(source_map)
        if request.map_ref != identity:
            _reject(DT_IDENTITY_MISMATCH, "The query must name this exact building map.")
        supplied = scope_provider.scope_for(request)
        if supplied is None:
            _reject(UNTRUSTED_DT_PERMISSION, "verified application scope is unavailable")
        scope = GraphScope.model_validate(supplied)
    except ValidationError as exc:
        raise GraphQueryError(tuple(violations_from_pydantic(exc))) from exc
    if scope.allowed_query != request:
        _reject(UNTRUSTED_DT_PERMISSION, "The allowed scope does not match the query.")
    if (
        request.target_entity_id not in scope.permitted_entity_ids
        or not set(request.relation_types).issubset(scope.permitted_relation_types)
        or not set(request.selected_attribute_ids).issubset(scope.permitted_attribute_ids)
    ):
        _reject(DT_PERMISSION_DENIED, "requested scope is not authorized")
    permitted_entities = set(scope.permitted_entity_ids)
    permitted_relations = set(scope.permitted_relation_ids)
    permitted_types = set(scope.permitted_relation_types)
    selected_attributes = set(request.selected_attribute_ids)
    visible = {}
    for entity in source_map.entities:
        if entity.entity_id not in permitted_entities:
            continue
        attributes = entity.attributes
        if not selected_attributes.issuperset(attributes):
            entity = entity.model_copy(update={"attributes": MappingProxyType({
                key: value for key, value in attributes.items() if key in selected_attributes
            })})
        visible[entity.entity_id] = entity
    target = visible.get(request.target_entity_id)
    if target is not None:
        _validate_target(request, target)
    relations = tuple(
        r
        for r in source_map.relations
        if r.relation_id in permitted_relations
        and r.kind in permitted_types
        and r.kind in request.relation_types
        and r.from_entity_id in visible
        and r.to_entity_id in visible
    )
    return PermittedGraph(
        request, source_map.data_as_of, scope.scope_complete, MappingProxyType(visible), relations
    )


def search_graph(graph: PermittedGraph) -> GraphSelection:
    """Run the checked search and keep its evidence, limits and issues."""
    request = graph.query
    target = graph._entities.get(request.target_entity_id)
    selected_ids, selected_relations, partial, depth_cut = walk_graph(
        request, target, graph._relations
    )
    entities, attribute_issues = _select_attributes(request, graph._entities, selected_ids)
    issues: list[MapReadIssue] = list(attribute_issues)
    if target is None:
        issues.append(
            MissingMapEntity(
                code=MISSING_TARGET,
                message="The saved map does not contain the allowed target.",
                entity_id=request.target_entity_id,
            )
        )
    if partial:
        issues.append(
            MapReadLimit(
                code=MAP_PARTIAL_RESULT,
                message="The search found more nodes than the requested limit.",
                limit="max_nodes",
            )
        )
    if depth_cut:
        issues.append(
            MapReadLimit(
                code=DEPTH_INSUFFICIENT,
                message="The location path is longer than the requested depth limit.",
                limit="max_depth",
            )
        )
    if not graph.scope_complete:
        issues.append(
            MapSourceIssue(
                code=SCOPE_INCOMPLETE,
                message="application policy cannot attest complete query scope",
            )
        )
    location, location_issues = find_location(
        request,
        target,
        selected_relations,
        complete=not partial and not depth_cut and graph.scope_complete,
    )
    issues.extend(location_issues)
    source_age = _check_map_age(graph.map_data_as_of, request)
    if source_age.status != "within_age_limit":
        issues.append(
            MapSourceIssue(
                code=STALE_SOURCE if source_age.status == "stale" else SOURCE_FROM_FUTURE,
                message="source coverage is stale"
                if source_age.status == "stale"
                else "source coverage is later than the explicit query time",
            )
        )
    codes = {issue.code for issue in issues}
    status: Literal["stale", "ambiguous", "unresolved", "resolved"] = (
        MAP_STALE
        if STALE_SOURCE in codes
        else MAP_AMBIGUOUS
        if AMBIGUOUS_LOCATION in codes
        else MAP_UNRESOLVED
        if codes
        else MAP_RESOLVED
    )
    return GraphSelection(
        query=request,
        map_data_as_of=graph.map_data_as_of,
        scope_complete=graph.scope_complete,
        entities=entities,
        relations=selected_relations,
        location=location,
        issues=tuple(
            sorted(issues, key=lambda d: write_stable_json(d.model_dump(mode="json")))
        ),
        source_age=source_age,
        resolution_status=status,
    )


def _reject(code: str, message: str) -> None:
    raise GraphQueryError((ContractViolation(code, (), message),))


def _validate_target(query: GraphQuery, target: Entity) -> None:
    if (
        query.kind == "parents"
        and target.kind not in LOCATION_KINDS
        or query.kind == "dependencies"
        and target.kind in LOCATION_KINDS
    ):
        _reject(INVALID_DT_QUERY, "known target kind is incompatible with the query")
    if query.kind == "location" and target.kind not in LOCATION_KINDS and query.max_depth == 0:
        _reject(INVALID_DT_QUERY, "location of an operational entity requires at least one hop")


def _select_attributes(
    query: GraphQuery, visible: Mapping[str, Entity], selected: tuple[str, ...]
) -> tuple[tuple[Entity, ...], tuple[MapReadIssue, ...]]:
    entities = []
    issues: list[MapReadIssue] = []
    for identity in selected:
        source = visible[identity]
        attributes = {}
        for attribute_id in sorted(query.selected_attribute_ids, key=write_stable_json):
            attribute = source.attributes.get(attribute_id)
            if attribute is None:
                issues.append(
                    MapAttributeIssue(
                        code=MISSING_ATTRIBUTE,
                        message="requested permitted attribute is absent",
                        entity_id=identity,
                        attribute_id=attribute_id,
                    )
                )
            else:
                attributes[attribute_id] = attribute
                if isinstance(attribute, UnknownAttribute):
                    issues.append(
                        MapAttributeIssue(
                            code=UNKNOWN_ATTRIBUTE,
                            message="requested permitted attribute is unknown",
                            entity_id=identity,
                            attribute_id=attribute_id,
                        )
                    )
        entities.append(
            Entity(
                entity_id=source.entity_id,
                kind=source.kind,
                label=source.label,
                sources=source.sources,
                attributes=attributes,
            )
        )
    return tuple(entities), tuple(issues)


def _check_map_age(map_data_as_of: UtcTimestamp, query: GraphQuery) -> SourceAge:
    duration = datetime.fromisoformat(query.as_of) - datetime.fromisoformat(map_data_as_of)
    age_us = (duration.days * 86400 + duration.seconds) * 1_000_000 + duration.microseconds
    integer, fraction = divmod(abs(age_us), 1000)
    age_ms = ("-" if age_us < 0 else "") + f"{integer}.{fraction:03d}"
    status: Literal["future", "stale", "within_age_limit"] = (
        "future"
        if age_us < 0
        else "stale"
        if age_us > query.map_age_limit.max_age_ms * 1000
        else "within_age_limit"
    )
    return SourceAge(status=status, age_ms=age_ms)
