"""Pinned synthetic DT suite: all 13 original fixtures plus 87 new cases."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

SNAPSHOT_SHA256 = "a7c1d1db03db1da33574b55d6bc98ba1612a1be3d7f0d8c884914a9e3314155c"
FIXTURE_SHA256 = "1032e8d07bc920f504961ca97773d1afbf486950b2785a0591f46e96c1181cac"
ORDINARY = frozenset({"sensor-location", "room-parents", "ahu-dependencies", "controller-connection"})


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    query_kind: str
    target_entity_id: str
    json_data: dict
    expected: dict
    execute_graph: Callable[[], dict]

    @property
    def group(self) -> str:
        if self.case_id.startswith("expanded-"):
            return "expanded"
        return "fixture_ordinary" if self.case_id in ORDINARY else "fixture_edge"


class SyntheticScope:
    """Fixture-only scope, independently shared by both benchmark arms."""

    def __init__(self, scope):
        self.scope = scope

    def scope_for(self, query):
        return self.scope if query == self.scope.bound_query else None


def _question(query) -> str:
    target = query.target_entity_id
    if query.kind == "location":
        return f"Determine the location of entity {target} under the supplied query constraints."
    if query.kind == "parents":
        return f"Trace the containment ancestors of entity {target} under the supplied query constraints."
    if query.kind == "dependencies":
        return f"Trace the direct and transitive outgoing dependencies of entity {target} under the supplied query constraints."
    if query.selected_attribute_ids:
        attributes = ", ".join(query.selected_attribute_ids)
        return f"Check the one-hop connections and the requested attribute(s) {attributes} for entity {target} under the supplied query constraints."
    return f"Determine the one-hop connections of entity {target} under the supplied query constraints."


def _project(result) -> dict:
    return {
        "entity_ids": sorted(entity.entity_id for entity in result.entities),
        "relation_ids": sorted(edge.relation_id for edge in result.relations),
        "resolution_status": result.resolution_status,
        "diagnostic_codes": sorted(diagnostic.code for diagnostic in result.diagnostics),
        "location": result.location.model_dump(mode="json"),
    }


def _json_facts(snapshot, query, visible, edges, scope_complete: bool) -> dict:
    # Compact repeated original provenance without dropping it. The prompt does
    # not include hidden entities, edge references to them, or answer selection.
    provenance = []
    provenance_index = {}

    def refs(entries):
        identifiers = []
        for entry in entries:
            value = entry.model_dump(mode="json")
            key = json.dumps(value, sort_keys=True, ensure_ascii=False)
            if key not in provenance_index:
                provenance_index[key] = len(provenance)
                provenance.append(value)
            identifiers.append(provenance_index[key])
        return identifiers

    source_refs = refs(snapshot.provenance)
    entities = []
    for entity in visible:
        value = entity.model_dump(mode="json")
        entities.append({
            "entity_id": entity.entity_id,
            "kind": entity.kind,
            "label": entity.label,
            "attributes": {key: value["attributes"][key]
                           for key in query.selected_attribute_ids if key in value["attributes"]},
            "provenance_refs": refs(entity.provenance),
        })
    relations = [{
        "relation_id": edge.relation_id,
        "kind": edge.kind,
        "from_entity_id": edge.from_entity_id,
        "to_entity_id": edge.to_entity_id,
        "provenance_refs": refs(edge.provenance),
    } for edge in edges]
    return {
        "snapshot_data_as_of": snapshot.data_as_of,
        "query_as_of": query.as_of,
        "max_snapshot_age_ms": query.freshness_policy.max_age_ms,
        "max_depth": query.max_depth,
        "max_nodes": query.max_nodes,
        "requested_relation_types": list(query.relation_types),
        "requested_attribute_ids": list(query.selected_attribute_ids),
        "scope_complete": scope_complete,
        "snapshot_provenance_refs": source_refs,
        "provenance_table": provenance,
        "entities": entities,
        "relations": relations,
    }


def load_cases(repo: Path) -> tuple[list[Case], dict]:
    from incident_platform.digital_twin.loader import load_dt_snapshot_json
    from incident_platform.digital_twin.query import select_graph, snapshot_identity
    from incident_platform.digital_twin.query_model import GraphScope
    from incident_platform.evaluation.dt_seed_benchmark import load_seed_query_fixtures

    snapshot_raw = (repo / "digital_twin/seed/dev-campus/r1.json").read_bytes()
    fixture_raw = (repo / "digital_twin/fixtures/dev-campus-r1.json").read_bytes()
    if (
        sha256(snapshot_raw).hexdigest() != SNAPSHOT_SHA256
        or sha256(fixture_raw).hexdigest() != FIXTURE_SHA256
    ):
        raise ValueError("exact synthetic snapshot or frozen fixture bytes differ")
    snapshot = load_dt_snapshot_json(snapshot_raw)
    fixtures = load_seed_query_fixtures(fixture_raw)
    identity = snapshot_identity(snapshot)
    snapshot_entities = {entity.entity_id for entity in snapshot.entities}
    if (
        len(fixtures.cases) != 13
        or not ORDINARY.issubset({fixture.fixture_id for fixture in fixtures.cases})
        or fixtures.snapshot_sha256 != SNAPSHOT_SHA256
    ):
        raise ValueError("unexpected exact 13-case fixture inventory")
    cases = []
    counts = {}
    for fixture in fixtures.cases:
        query = fixture.query
        hidden = set(fixture.hidden_entity_ids)
        if not hidden.issubset(snapshot_entities) or query.snapshot != identity:
            raise ValueError(f"unexpected scope or query identity for {fixture.fixture_id}")
        visible_ids = snapshot_entities - hidden
        visible = sorted(
            (entity for entity in snapshot.entities if entity.entity_id in visible_ids),
            key=lambda entity: entity.entity_id,
        )
        # Represent all source edge kinds available under the fixture entity scope.
        # Requested kind filtering occurs during query execution, not in prompt preparation.
        edges = sorted((edge for edge in snapshot.relations
                        if edge.from_entity_id in visible_ids and edge.to_entity_id in visible_ids),
                       key=lambda edge: edge.relation_id)
        scope = SyntheticScope(GraphScope(
            bound_query=query,
            # The stock synthetic fixture scopes permit querying an absent target
            # without disclosing it as present among source nodes.
            permitted_entity_ids=tuple(sorted((snapshot_entities | {query.target_entity_id}) - hidden)),
            permitted_relation_ids=tuple(edge.relation_id for edge in edges),
            permitted_relation_types=tuple(sorted(set(query.relation_types) | {edge.kind for edge in edges})),
            permitted_attribute_ids=query.selected_attribute_ids,
            scope_complete=fixture.scope_complete,
        ))

        def execute_graph(query=query, scope=scope) -> dict:
            return _project(select_graph(snapshot, query, scope_provider=scope))

        case_id = fixture.fixture_id
        counts[case_id] = {"json_entities": len(visible), "json_edges": len(edges)}
        cases.append(Case(
            case_id, _question(query), query.kind, query.target_entity_id,
            _json_facts(snapshot, query, visible, edges, fixture.scope_complete),
            fixture.expected.model_dump(mode="json"), execute_graph,
        ))

    from expanded_cases import build_expanded

    expanded = build_expanded(snapshot, cases)
    for case in expanded:
        counts[case.case_id] = {"json_entities": len(case.json_data["entities"]),
                                "json_edges": len(case.json_data["relations"])}
    cases.extend(expanded)
    return cases, {
        "original_fixtures": 13, "supplemental_queries": len(expanded),
        "supplemental_reference": "independent recursive SQLite oracle over canonical source edges",
        "source": "synthetic-dev-campus-r1",
        "synthetic_snapshots": 1,
        "snapshot_sha256": SNAPSHOT_SHA256,
        "fixture_sha256": FIXTURE_SHA256,
        "snapshot_entities": len(snapshot.entities),
        "snapshot_relations": len(snapshot.relations),
        "expected_reference": "exact projection from the pinned committed fixture file; synthetic-dev pending review",
        "snapshot_fixture_scope": "shared_authorized_snapshot_visibility",
        "case_scope_counts": counts,
    }
