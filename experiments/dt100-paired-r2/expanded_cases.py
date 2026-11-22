"""Frozen supplemental coverage on the same authored synthetic SIMS snapshot."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dt_cases import Case
    from incident_platform.digital_twin.model import DtSnapshot

PLACE_KINDS = frozenset({"building", "area", "room"})
EXPECTED_KINDS = {"location": 53, "parents": 22, "dependencies": 2, "relations": 10}

# Room-side incident readout rather than device-side location; plus directed
# contains edges for the three floors. No model or native result chose them.
ROOM_INVENTORY = (
    "bldg-a.fl-2.rm-201", "bldg-a.fl-2.rm-202", "bldg-a.fl-2.corridor-east",
    "bldg-a.fl-3.rm-301", "bldg-a.fl-3.rm-302",
    "bldg-a.fl-5.rm-501", "bldg-a.fl-5.rm-505",
)


@dataclass(frozen=True)
class Spec:
    kind: str
    target: str
    relation_types: tuple[str, ...]
    depth: int

    @property
    def case_id(self) -> str:
        return f"expanded-{self.kind}-{self.target.replace('.', '-')}-depth-{self.depth}"


def _specs(entities, base_cases) -> tuple[Spec, ...]:
    original_pairs = {(case.query_kind, case.target_entity_id) for case in base_cases}
    specs = [
        Spec("location", entity.entity_id, ("contains", "located_in"), 4)
        for entity in entities
        if entity.kind not in PLACE_KINDS and ("location", entity.entity_id) not in original_pairs
    ]
    specs.extend(
        Spec("parents", entity.entity_id, ("contains",), 4)
        for entity in entities
        if entity.kind in {"area", "room"} and ("parents", entity.entity_id) not in original_pairs
    )
    specs.extend((
        Spec("dependencies", "power-panel-3", ("depends_on",), 4),
        Spec("dependencies", "bldg-a.fl-3.ahu-3", ("depends_on",), 1),
    ))
    specs.extend(Spec("relations", target, ("located_in",), 1) for target in ROOM_INVENTORY)
    specs.extend(Spec("relations", f"bldg-a.fl-{floor}", ("contains",), 1) for floor in (2, 3, 5))
    if (
        len(specs) != 87 or len({spec.case_id for spec in specs}) != 87
        or Counter(spec.kind for spec in specs) != EXPECTED_KINDS
        or not {spec.target for spec in specs}.issubset({entity.entity_id for entity in entities})
    ):
        raise ValueError("pinned 87-case supplemental specification inventory differs")
    return tuple(specs)


def _question(spec: Spec) -> str:
    if spec.kind == "location":
        return f"Determine the location of entity {spec.target} under the supplied query constraints."
    if spec.kind == "parents":
        return f"Trace the containment ancestors of entity {spec.target} under the supplied query constraints."
    if spec.kind == "dependencies" and spec.depth == 1:
        return f"List the direct outgoing dependencies of {spec.target} within one hop."
    if spec.kind == "dependencies":
        return f"Trace the direct and transitive outgoing dependencies of {spec.target}."
    if spec.relation_types == ("located_in",):
        return f"List the stored one-hop located_in relations touching {spec.target} in either direction."
    return f"List the stored one-hop contains relations touching {spec.target} in either direction."


def _arcs(spec: Spec, edges) -> list[tuple[str, str, str]]:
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


def _reference(connection, spec: Spec, edges) -> dict:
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
        raise ValueError("supplemental reference exceeded fixed node bound")
    status, diagnostics = "resolved", []
    location = {"status": "not_requested"}
    if spec.kind == "location":
        # Supplemental location queries deliberately cover physical assets/devices/
        # sensors. Multiple candidate locations are ordered by selected containment.
        candidates = {
            edge.to_entity_id for edge in edges
            if edge.kind == "located_in" and edge.from_entity_id == spec.target
            and edge.relation_id in relation_ids
        }
        parent_by_child = {
            edge.to_entity_id: edge.from_entity_id for edge in edges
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
            diagnostics, location, status = ["DEPTH_INSUFFICIENT"], {"status": "unresolved"}, "unresolved"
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
                diagnostics, location, status = ["AMBIGUOUS_LOCATION"], {"status": "ambiguous"}, "ambiguous"
        else:
            diagnostics, location, status = ["MISSING_LOCATION"], {"status": "unresolved"}, "unresolved"
    return {
        "entity_ids": sorted(reached),
        "relation_ids": relation_ids,
        "resolution_status": status,
        "diagnostic_codes": diagnostics,
        "location": location,
    }


def build_expanded(snapshot: DtSnapshot, base_cases: list[Case]) -> list[Case]:
    from dt_cases import Case, SyntheticScope, _json_facts, _project
    from incident_platform.digital_twin.query import select_graph, snapshot_identity
    from incident_platform.digital_twin.query_model import FreshnessPolicy, GraphQuery, GraphScope

    entities = sorted(snapshot.entities, key=lambda item: item.entity_id)
    edges = sorted(snapshot.relations, key=lambda item: item.relation_id)
    # 87 rows are selected before either answer implementation executes.
    specs = _specs(entities, base_cases)
    identity = snapshot_identity(snapshot)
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
                snapshot=identity,
                kind=spec.kind,
                target_entity_id=spec.target,
                relation_types=spec.relation_types,
                selected_attribute_ids=(),
                max_depth=spec.depth,
                max_nodes=100,
                as_of=snapshot.data_as_of,
                freshness_policy=FreshnessPolicy(
                    policy_id="synthetic-dev-freshness", policy_version="r1", max_age_ms=60_000
                ),
            )
            scope = SyntheticScope(GraphScope(
                bound_query=query,
                permitted_entity_ids=entity_ids,
                permitted_relation_ids=edge_ids,
                permitted_relation_types=allowed_relation_types,
                permitted_attribute_ids=(),
                scope_complete=True,
            ))

            def execute_graph(query=query, scope=scope) -> dict:
                return _project(select_graph(snapshot, query, scope_provider=scope))

            cases.append(Case(
                spec.case_id, _question(spec), spec.kind, spec.target,
                _json_facts(snapshot, query, entities, edges, True), expected, execute_graph,
            ))
    finally:
        connection.close()
    return cases
