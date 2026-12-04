"""Search the links allowed by a Digital Twin query."""

from collections import deque

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.map_check_codes import AMBIGUOUS_LOCATION, MISSING_LOCATION
from incident_platform.digital_twin.map_model import (
    LOCATION_KINDS,
    RELATION_CONTAINS,
    Entity,
    Relation,
)
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    LocationResult,
    MapReadIssue,
    MissingMapEntity,
    NotRequestedLocation,
    ResolvedLocation,
    UnclearMapLocation,
    UnresolvedLocation,
)
from incident_platform.digital_twin.result_status import (
    LOCATION_AMBIGUOUS,
    LOCATION_NOT_REQUESTED,
    LOCATION_RESOLVED,
    LOCATION_UNRESOLVED,
)


def _link_neighbors(
    query: GraphQuery, target: Entity | None, relations: tuple[Relation, ...]
) -> dict[str, list[tuple[str, Relation]]]:
    adjacency: dict[str, list[tuple[str, Relation]]] = {}
    for relation in relations:
        source, destination = relation.from_entity_id, relation.to_entity_id
        if query.kind == "parents" or query.kind == "location" and relation.kind == RELATION_CONTAINS:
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
            key=lambda pair: (write_stable_json(pair[0]), write_stable_json(pair[1].relation_id))
        )
    return adjacency


def walk_graph(
    query: GraphQuery, target: Entity | None, relations: tuple[Relation, ...]
) -> tuple[tuple[str, ...], tuple[Relation, ...], bool, bool]:
    """Walk permitted links with this query’s direction, depth and node limits."""
    if target is None:
        return (), (), False, False
    adjacency = _link_neighbors(query, target, relations)
    selected = {target.entity_id: 0}
    visit_queue = deque([target.entity_id])
    traversed: dict[str, Relation] = {}
    partial = depth_cut = False
    while visit_queue:
        identity = visit_queue.popleft()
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
                visit_queue.append(neighbor)
            traversed[relation.relation_id] = relation
    return (
        tuple(selected),
        tuple(sorted(traversed.values(), key=lambda r: write_stable_json(r.relation_id))),
        partial,
        depth_cut,
    )


def find_location(
    query: GraphQuery,
    target: Entity | None,
    relations: tuple[Relation, ...],
    *,
    complete: bool,
) -> tuple[LocationResult, tuple[MapReadIssue, ...]]:
    if query.kind != "location":
        return NotRequestedLocation(status=LOCATION_NOT_REQUESTED), ()
    if target is None or not complete:
        return UnresolvedLocation(status=LOCATION_UNRESOLVED), ()
    candidates = (
        {target.entity_id}
        if target.kind in LOCATION_KINDS
        else {
            relation.to_entity_id
            for relation in relations
            if relation.kind == "located_in" and relation.from_entity_id == target.entity_id
        }
    )
    if not candidates:
        return UnresolvedLocation(status=LOCATION_UNRESOLVED), (
            MissingMapEntity(
                code=MISSING_LOCATION,
                message="complete permitted search has no authored location",
                entity_id=target.entity_id,
            ),
        )
    parents = {r.to_entity_id: r.from_entity_id for r in relations if r.kind == RELATION_CONTAINS}
    proven_ancestors: set[str] = set()
    for candidate in sorted(candidates, key=write_stable_json):
        current = parents.get(candidate)
        # Follow each ancestor once using the links returned by the query.
        while current is not None and current not in proven_ancestors:
            proven_ancestors.add(current)
            current = parents.get(current)
    most_specific = candidates - proven_ancestors
    if len(most_specific) == 1:
        return ResolvedLocation(status=LOCATION_RESOLVED, entity_id=next(iter(most_specific))), ()
    return UnresolvedLocation(status=LOCATION_AMBIGUOUS), (
        UnclearMapLocation(
            code=AMBIGUOUS_LOCATION,
            message="complete authored location candidates are incomparable",
            entity_id=target.entity_id,
            candidate_entity_ids=tuple(sorted(most_specific, key=write_stable_json)),
        ),
    )
