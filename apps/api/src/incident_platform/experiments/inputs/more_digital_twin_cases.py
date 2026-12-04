"""Add questions with answers checked by a separate SQLite query."""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    DEPTH_INSUFFICIENT,
    MISSING_LOCATION,
)
from incident_platform.digital_twin.map_model import (
    LOCATION_KINDS,
    DigitalTwinMap,
    Entity,
    Relation,
    RelationKind,
)
from incident_platform.digital_twin.query_model import GraphQuery, QueryKind
from incident_platform.experiments.inputs.digital_twin_cases import (
    Case,
    JsonObject,
    SyntheticScope,
    build_case_facts,
    select_answer_fields,
)

EXPECTED_KINDS = {"location": 53, "parents": 22, "dependencies": 2, "relations": 10}

# Room-side incident readout rather than device-side location; plus directed
# contains edges for the three floors. No model or native result chose them.
ROOM_INVENTORY = (
    "bldg-a.fl-2.rm-201",
    "bldg-a.fl-2.rm-202",
    "bldg-a.fl-2.corridor-east",
    "bldg-a.fl-3.rm-301",
    "bldg-a.fl-3.rm-302",
    "bldg-a.fl-5.rm-501",
    "bldg-a.fl-5.rm-505",
)


@dataclass(frozen=True)
class Spec:
    kind: QueryKind
    target: str
    relation_types: tuple[RelationKind, ...]
    depth: int

    @property
    def case_id(self) -> str:
        return f"expanded-{self.kind}-{self.target.replace('.', '-')}-depth-{self.depth}"


def _specs(entities: Sequence[Entity], base_cases: Sequence[Case]) -> tuple[Spec, ...]:
    original_pairs = {(case.query_kind, case.target_entity_id) for case in base_cases}
    specs = [
        Spec("location", entity.entity_id, ("contains", "located_in"), 4)
        for entity in entities
        if entity.kind not in LOCATION_KINDS
        and ("location", entity.entity_id) not in original_pairs
    ]
    specs.extend(
        Spec("parents", entity.entity_id, ("contains",), 4)
        for entity in entities
        if entity.kind in {"area", "room"} and ("parents", entity.entity_id) not in original_pairs
    )
    specs.extend(
        (
            Spec("dependencies", "power-panel-3", ("depends_on",), 4),
            Spec("dependencies", "bldg-a.fl-3.ahu-3", ("depends_on",), 1),
        )
    )
    specs.extend(Spec("relations", target, ("located_in",), 1) for target in ROOM_INVENTORY)
    specs.extend(Spec("relations", f"bldg-a.fl-{floor}", ("contains",), 1) for floor in (2, 3, 5))
    if (
        len(specs) != 87
        or len({spec.case_id for spec in specs}) != 87
        or Counter(spec.kind for spec in specs) != EXPECTED_KINDS
        or not {spec.target for spec in specs}.issubset({entity.entity_id for entity in entities})
    ):
        raise ValueError("pinned 87-case supplemental specification inventory differs")
    return tuple(specs)


def _question(spec: Spec) -> str:
    if spec.kind == "location":
        return (
            f"Determine the location of entity {spec.target} under the supplied query constraints."
        )
    if spec.kind == "parents":
        return f"Trace the containment ancestors of entity {spec.target} under the supplied query constraints."
    if spec.kind == "dependencies" and spec.depth == 1:
        return f"List the direct outgoing dependencies of {spec.target} within one hop."
    if spec.kind == "dependencies":
        return f"Trace the direct and transitive outgoing dependencies of {spec.target}."
    if spec.relation_types == ("located_in",):
        return f"List the stored one-hop located_in relations touching {spec.target} in either direction."
    return f"List the stored one-hop contains relations touching {spec.target} in either direction."


def _arcs(spec: Spec, edges: Sequence[Relation]) -> list[tuple[str, str, str]]:
    result = []
    for edge in edges:
        if edge.kind not in spec.relation_types:
            continue
        source, target = edge.from_entity_id, edge.to_entity_id
        if spec.kind == "parents" or (spec.kind == "location" and edge.kind == "contains"):
            result.append((target, source, edge.relation_id))
        elif spec.kind == "dependencies" or (spec.kind == "location" and source == spec.target):
            result.append((source, target, edge.relation_id))
        elif spec.kind == "relations":
            if source == spec.target:
                result.append((source, target, edge.relation_id))
            if target == spec.target:
                result.append((target, source, edge.relation_id))
    return result


def _reference(connection: sqlite3.Connection, spec: Spec, edges: Sequence[Relation]) -> JsonObject:
    """Answer using relational path closure, independent of SIMS BFS execution."""
    connection.execute("DELETE FROM arcs")
    connection.executemany("INSERT INTO arcs VALUES (?, ?, ?)", _arcs(spec, edges))
    rows = connection.execute(
        """
        WITH RECURSIVE paths(node, depth, final_edge) AS (
            VALUES (?, 0, NULL)
            UNION
            SELECT arcs.dst, paths.depth + 1, arcs.edge_id
            FROM paths JOIN arcs ON arcs.src = paths.node
            WHERE paths.depth < ?
        )
        SELECT node, depth, final_edge FROM paths
        """,
        (spec.target, spec.depth),
    ).fetchall()
    reached = {node for node, _, _ in rows}
    relation_ids = sorted({edge_id for _, _, edge_id in rows if edge_id is not None})
    if len(reached) > 80:
        raise ValueError("The comparison search exceeded the node limit.")
    status = "resolved"
    issues: list[str] = []
    location = {"status": "not_requested"}
    if spec.kind == "location":
        # Supplemental location queries deliberately cover physical assets/devices/
        # sensors. Multiple candidate locations are ordered by selected containment.
        candidates = {
            edge.to_entity_id
            for edge in edges
            if edge.kind == "located_in"
            and edge.from_entity_id == spec.target
            and edge.relation_id in relation_ids
        }
        parent_by_child = {
            edge.to_entity_id: edge.from_entity_id
            for edge in edges
            if edge.kind == "contains" and edge.relation_id in relation_ids
        }
        if connection.execute(
            """
            WITH RECURSIVE reached(node, depth) AS (
                VALUES (?, 0)
                UNION
                SELECT arcs.dst, reached.depth + 1
                FROM reached JOIN arcs ON arcs.src = reached.node
                WHERE reached.depth < ?
            )
            SELECT 1 FROM reached JOIN arcs ON arcs.src = reached.node WHERE depth = ? LIMIT 1
            """,
            (spec.target, spec.depth, spec.depth),
        ).fetchone():
            issues, location, status = (
                [DEPTH_INSUFFICIENT],
                {"status": "unresolved"},
                "unresolved",
            )
        elif candidates:
            ancestors = set()
            for candidate in candidates:
                current = candidate
                while current in parent_by_child:
                    current = parent_by_child[current]
                    ancestors.add(current)
            most_specific = sorted(candidates - ancestors)
            if len(most_specific) == 1:
                location = {"status": "resolved", "entity_id": most_specific[0]}
            else:
                issues, location, status = (
                    [AMBIGUOUS_LOCATION],
                    {"status": "ambiguous"},
                    "ambiguous",
                )
        else:
            issues, location, status = (
                [MISSING_LOCATION],
                {"status": "unresolved"},
                "unresolved",
            )
    return {
        "entity_ids": sorted(reached),
        "relation_ids": relation_ids,
        "resolution_status": status,
        "issue_codes": issues,
        "location": location,
    }


def build_more_cases(building_data: DigitalTwinMap, base_cases: Sequence[Case]) -> list[Case]:
    from incident_platform.digital_twin.query import get_map_identity, select_graph
    from incident_platform.digital_twin.query_model import GraphScope, MapAgeLimit

    entities = sorted(building_data.entities, key=lambda item: item.entity_id)
    edges = sorted(building_data.relations, key=lambda item: item.relation_id)
    # 87 rows are selected before either answer implementation executes.
    specs = _specs(entities, base_cases)
    identity = get_map_identity(building_data)
    entity_ids = tuple(entity.entity_id for entity in entities)
    edge_ids = tuple(edge.relation_id for edge in edges)
    allowed_relation_types = tuple(sorted({edge.kind for edge in edges}))
    cases = []
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE arcs (src TEXT, dst TEXT, edge_id TEXT)")
        for spec in specs:
            expected = _reference(connection, spec, edges)
            query = GraphQuery(
                query_id=spec.case_id,
                map_ref=identity,
                kind=spec.kind,
                target_entity_id=spec.target,
                relation_types=spec.relation_types,
                selected_attribute_ids=(),
                max_depth=spec.depth,
                max_nodes=100,
                as_of=building_data.data_as_of,
                map_age_limit=MapAgeLimit(
                    policy_id="campus-map-age-limit", max_age_ms=60_000
                ),
            )
            scope = SyntheticScope(
                GraphScope(
                    allowed_query=query,
                    permitted_entity_ids=entity_ids,
                    permitted_relation_ids=edge_ids,
                    permitted_relation_types=allowed_relation_types,
                    permitted_attribute_ids=(),
                    scope_complete=True,
                )
            )

            def execute_graph(
                query: GraphQuery = query, scope: SyntheticScope = scope
            ) -> JsonObject:
                return select_answer_fields(
                    select_graph(building_data, query, scope_provider=scope)
                )

            cases.append(
                Case(
                    spec.case_id,
                    _question(spec),
                    spec.kind,
                    spec.target,
                    build_case_facts(building_data, query, entities, edges, True),
                    expected,
                    execute_graph,
                )
            )
    finally:
        connection.close()
    return cases
