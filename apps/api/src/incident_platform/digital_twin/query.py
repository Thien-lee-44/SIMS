"""Pure bounded graph selection beneath the future trusted context service.

The application chooses the scope provider. Neither this function nor its result
is an authorization endpoint, StateBinding verifier or dt_context reader.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from typing import Literal, Protocol

import rfc8785
from pydantic import ValidationError

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.digital_twin.canonical import hash_dt_snapshot
from incident_platform.digital_twin.loader import DtSnapshotValidationError
from incident_platform.digital_twin.model import DtSnapshot, Entity, Relation, UnknownAttribute
from incident_platform.digital_twin.query_model import (
    AmbiguousLocationDiagnostic,
    AttributeDiagnostic,
    BoundDiagnostic,
    Diagnostic,
    EntityDiagnostic,
    Freshness,
    GraphQuery,
    GraphScope,
    GraphSelection,
    LocationResult,
    NotRequestedLocation,
    ResolvedLocation,
    SnapshotIdentity,
    SourceDiagnostic,
    UnresolvedLocation,
)

_LOCATION_KINDS = frozenset({"building", "area", "room"})


class GraphQueryError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} Digital Twin graph-query violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"schema_id": "dt_context", "violations": [v.to_dict() for v in self.violations]}


class GraphScopeProvider(Protocol):
    """Application-owned policy adapter; never selected from model/request data.

    It must independently authorize this exact query and attest completeness.
    Permission identity/provenance verification remains the outer service's gate.
    Return None when no verified scope is available; provider failures propagate.
    """

    def scope_for(self, query: GraphQuery) -> GraphScope | None: ...


def snapshot_identity(snapshot: DtSnapshot) -> SnapshotIdentity:
    validated = _validated_snapshot(snapshot)
    return SnapshotIdentity(
        dt_snapshot_id=validated.dt_snapshot_id,
        dt_snapshot_version=validated.dt_snapshot_version,
        **asdict(hash_dt_snapshot(validated)),
    )


def select_graph(
    snapshot: DtSnapshot, query: GraphQuery, *, scope_provider: GraphScopeProvider
) -> GraphSelection:
    """Compute only permitted bounded graph data; never mutate source or State."""
    retained = _validated_snapshot(snapshot)
    try:
        request = GraphQuery.model_validate(query)
        identity = SnapshotIdentity(
            dt_snapshot_id=retained.dt_snapshot_id,
            dt_snapshot_version=retained.dt_snapshot_version,
            **asdict(hash_dt_snapshot(retained)),
        )
        if request.snapshot != identity:
            _reject("DT_IDENTITY_MISMATCH", "query must name this exact retained snapshot")
        supplied = scope_provider.scope_for(request)
        if supplied is None:
            _reject("UNTRUSTED_DT_PERMISSION", "verified application scope is unavailable")
        scope = GraphScope.model_validate(supplied)
    except ValidationError as exc:
        raise GraphQueryError(tuple(violations_from_pydantic(exc))) from exc
    if scope.bound_query != request:
        _reject("UNTRUSTED_DT_PERMISSION", "scope is not bound to the complete normalized query")
    if (
        request.target_entity_id not in scope.permitted_entity_ids
        or not set(request.relation_types).issubset(scope.permitted_relation_types)
        or not set(request.selected_attribute_ids).issubset(scope.permitted_attribute_ids)
    ):
        _reject("DT_PERMISSION_DENIED", "requested scope is not authorized")
    permitted_entities = set(scope.permitted_entity_ids)
    permitted_relations = set(scope.permitted_relation_ids)
    permitted_types = set(scope.permitted_relation_types)
    visible = {e.entity_id: e for e in retained.entities if e.entity_id in permitted_entities}
    target = visible.get(request.target_entity_id)
    if target is not None:
        _validate_target(request, target)
    relations = tuple(
        r
        for r in retained.relations
        if r.relation_id in permitted_relations
        and r.kind in permitted_types
        and r.kind in request.relation_types
        and r.from_entity_id in visible
        and r.to_entity_id in visible
    )
    adjacency = _adjacency(request, target, relations)
    selected_ids, selected_relations, partial, depth_cut = _traverse(request, target, adjacency)
    entities, attribute_diagnostics = _select_attributes(request, visible, selected_ids)
    diagnostics: list[Diagnostic] = list(attribute_diagnostics)
    if target is None:
        diagnostics.append(
            EntityDiagnostic(
                code="MISSING_TARGET",
                message="permitted target is absent from the retained snapshot",
                entity_id=request.target_entity_id,
            )
        )
    if partial:
        diagnostics.append(
            BoundDiagnostic(
                code="PARTIAL_RESULT",
                message="eligible in-depth nodes exceed the explicit node bound",
                limit="max_nodes",
            )
        )
    if depth_cut:
        diagnostics.append(
            BoundDiagnostic(
                code="DEPTH_INSUFFICIENT",
                message="location ancestry proof exceeds the depth bound",
                limit="max_depth",
            )
        )
    if not scope.scope_complete:
        diagnostics.append(
            SourceDiagnostic(
                code="SCOPE_INCOMPLETE",
                message="application policy cannot attest complete query scope",
            )
        )
    location, location_diagnostics = _location(
        request,
        target,
        selected_relations,
        complete=not partial and not depth_cut and scope.scope_complete,
    )
    diagnostics.extend(location_diagnostics)
    freshness = _freshness(retained, request)
    if freshness.status != "fresh":
        diagnostics.append(
            SourceDiagnostic(
                code="STALE_SOURCE" if freshness.status == "stale" else "SOURCE_FROM_FUTURE",
                message="source coverage is stale"
                if freshness.status == "stale"
                else "source coverage is later than the explicit query time",
            )
        )
    codes = {diagnostic.code for diagnostic in diagnostics}
    status: Literal["stale", "ambiguous", "unresolved", "resolved"] = (
        "stale"
        if "STALE_SOURCE" in codes
        else "ambiguous"
        if "AMBIGUOUS_LOCATION" in codes
        else "unresolved"
        if codes
        else "resolved"
    )
    return GraphSelection(
        query=request,
        snapshot_data_as_of=retained.data_as_of,
        scope_complete=scope.scope_complete,
        entities=entities,
        relations=selected_relations,
        location=location,
        diagnostics=tuple(
            sorted(diagnostics, key=lambda d: rfc8785.dumps(d.model_dump(mode="json")))
        ),
        freshness=freshness,
        resolution_status=status,
    )


def _reject(code: str, message: str) -> None:
    raise GraphQueryError((ContractViolation(code, (), message),))


def _validate_target(query: GraphQuery, target: Entity) -> None:
    if (
        query.kind == "parents"
        and target.kind not in _LOCATION_KINDS
        or query.kind == "dependencies"
        and target.kind in _LOCATION_KINDS
    ):
        _reject("INVALID_DT_QUERY", "known target kind is incompatible with the query")
    if query.kind == "location" and target.kind not in _LOCATION_KINDS and query.max_depth == 0:
        _reject("INVALID_DT_QUERY", "location of an operational entity requires at least one hop")


def _adjacency(
    query: GraphQuery, target: Entity | None, relations: tuple[Relation, ...]
) -> dict[str, list[tuple[str, Relation]]]:
    adjacency: dict[str, list[tuple[str, Relation]]] = {}
    for relation in relations:
        source, destination = relation.from_entity_id, relation.to_entity_id
        if query.kind == "parents" or query.kind == "location" and relation.kind == "contains":
            adjacency.setdefault(destination, []).append((source, relation))
        elif query.kind == "dependencies":
            adjacency.setdefault(source, []).append((destination, relation))
        elif query.kind == "location":
            if target is not None and source == target.entity_id:
                adjacency.setdefault(source, []).append((destination, relation))
        else:
            if source == query.target_entity_id:
                adjacency.setdefault(source, []).append((destination, relation))
            if destination == query.target_entity_id:
                adjacency.setdefault(destination, []).append((source, relation))
    for neighbors in adjacency.values():
        neighbors.sort(
            key=lambda pair: (rfc8785.dumps(pair[0]), rfc8785.dumps(pair[1].relation_id))
        )
    return adjacency


def _traverse(
    query: GraphQuery, target: Entity | None, adjacency: Mapping[str, list[tuple[str, Relation]]]
) -> tuple[tuple[str, ...], tuple[Relation, ...], bool, bool]:
    if target is None:
        return (), (), False, False
    selected = {target.entity_id: 0}
    pending = deque([target.entity_id])
    traversed: dict[str, Relation] = {}
    partial = depth_cut = False
    while pending:
        identity = pending.popleft()
        depth = selected[identity]
        neighbors = adjacency.get(identity, ())
        if depth == query.max_depth:
            if query.kind == "location" and neighbors:
                depth_cut = True
            continue
        for neighbor, relation in neighbors:
            if neighbor not in selected:
                if len(selected) == query.max_nodes:
                    partial = True
                    continue
                selected[neighbor] = depth + 1
                pending.append(neighbor)
            traversed[relation.relation_id] = relation
    return (
        tuple(selected),
        tuple(sorted(traversed.values(), key=lambda r: rfc8785.dumps(r.relation_id))),
        partial,
        depth_cut,
    )


def _select_attributes(
    query: GraphQuery, visible: Mapping[str, Entity], selected: tuple[str, ...]
) -> tuple[tuple[Entity, ...], tuple[Diagnostic, ...]]:
    entities = []
    diagnostics: list[Diagnostic] = []
    for identity in selected:
        source = visible[identity]
        attributes = {}
        for attribute_id in sorted(query.selected_attribute_ids, key=rfc8785.dumps):
            attribute = source.attributes.get(attribute_id)
            if attribute is None:
                diagnostics.append(
                    AttributeDiagnostic(
                        code="MISSING_ATTRIBUTE",
                        message="requested permitted attribute is absent",
                        entity_id=identity,
                        attribute_id=attribute_id,
                    )
                )
            else:
                attributes[attribute_id] = attribute
                if isinstance(attribute, UnknownAttribute):
                    diagnostics.append(
                        AttributeDiagnostic(
                            code="UNKNOWN_ATTRIBUTE",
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
                provenance=source.provenance,
                attributes=attributes,
            )
        )
    return tuple(entities), tuple(diagnostics)


def _location(
    query: GraphQuery,
    target: Entity | None,
    relations: tuple[Relation, ...],
    *,
    complete: bool,
) -> tuple[LocationResult, tuple[Diagnostic, ...]]:
    if query.kind != "location":
        return NotRequestedLocation(status="not_requested"), ()
    if target is None or not complete:
        return UnresolvedLocation(status="unresolved"), ()
    candidates = (
        {target.entity_id}
        if target.kind in _LOCATION_KINDS
        else {
            relation.to_entity_id
            for relation in relations
            if relation.kind == "located_in" and relation.from_entity_id == target.entity_id
        }
    )
    if not candidates:
        return UnresolvedLocation(status="unresolved"), (
            EntityDiagnostic(
                code="MISSING_LOCATION",
                message="complete permitted search has no authored location",
                entity_id=target.entity_id,
            ),
        )
    parents = {r.to_entity_id: r.from_entity_id for r in relations if r.kind == "contains"}
    proven_ancestors: set[str] = set()
    for candidate in sorted(candidates, key=rfc8785.dumps):
        current = parents.get(candidate)
        # Every walk uses returned proof edges only. Stop at cached ancestry so
        # a source with many candidates on one chain remains linear in its graph.
        while current is not None and current not in proven_ancestors:
            proven_ancestors.add(current)
            current = parents.get(current)
    most_specific = candidates - proven_ancestors
    if len(most_specific) == 1:
        return ResolvedLocation(status="resolved", entity_id=next(iter(most_specific))), ()
    return UnresolvedLocation(status="ambiguous"), (
        AmbiguousLocationDiagnostic(
            code="AMBIGUOUS_LOCATION",
            message="complete authored location candidates are incomparable",
            entity_id=target.entity_id,
            candidate_entity_ids=tuple(sorted(most_specific, key=rfc8785.dumps)),
        ),
    )


def _freshness(snapshot: DtSnapshot, query: GraphQuery) -> Freshness:
    duration = datetime.fromisoformat(query.as_of) - datetime.fromisoformat(snapshot.data_as_of)
    age_us = (duration.days * 86400 + duration.seconds) * 1_000_000 + duration.microseconds
    integer, fraction = divmod(abs(age_us), 1000)
    age_ms = ("-" if age_us < 0 else "") + f"{integer}.{fraction:03d}"
    status: Literal["future", "stale", "fresh"] = (
        "future"
        if age_us < 0
        else "stale"
        if age_us > query.freshness_policy.max_age_ms * 1000
        else "fresh"
    )
    return Freshness(status=status, age_ms=age_ms)


def _validated_snapshot(snapshot: DtSnapshot) -> DtSnapshot:
    try:
        return DtSnapshot.model_validate(snapshot)
    except ValidationError as exc:
        raise DtSnapshotValidationError(tuple(violations_from_pydantic(exc))) from exc
