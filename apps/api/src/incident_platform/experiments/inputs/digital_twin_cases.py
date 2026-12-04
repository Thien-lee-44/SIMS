"""Build the Digital Twin question set from the checked source data."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from incident_platform.common.content_hash import hash_bytes
from incident_platform.digital_twin.map_model import (
    DigitalTwinMap,
    Entity,
    Relation,
    SourceCitation,
)
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    QueryKind,
)

BUILDING_DATA_SHA256 = "e08488e4e4da4b39b4e55e0de1fd3ce1457c5fa091c53f539736ce06a9286732"
QUESTION_SET_SHA256 = "84cd4600676280fb116f8dd71dab8cc644a8a766ee04853b9468c7ba26461656"
ORDINARY = frozenset(
    {"sensor-location", "room-parents", "ahu-dependencies", "controller-connection"}
)

type JsonObject = dict[str, Any]  # Saved JSON has nested fields checked by their readers.


@dataclass(frozen=True)
class Case:
    case_id: str
    question: str
    query_kind: QueryKind
    target_entity_id: str
    json_data: JsonObject
    expected: JsonObject
    execute_graph: Callable[[], JsonObject]

    @property
    def group(self) -> str:
        if self.case_id.startswith("expanded-"):
            return "expanded"
        return "sample_questions" if self.case_id in ORDINARY else "sample_edge_cases"


class SyntheticScope:
    """Allow only the stored query and scope shared by both sides."""

    def __init__(self, scope: GraphScope) -> None:
        self.scope = scope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope if query == self.scope.allowed_query else None


def _question(query: GraphQuery) -> str:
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


def select_answer_fields(result: GraphSelection) -> JsonObject:
    return {
        "entity_ids": sorted(entity.entity_id for entity in result.entities),
        "relation_ids": sorted(edge.relation_id for edge in result.relations),
        "resolution_status": result.resolution_status,
        "issue_codes": sorted(issue.code for issue in result.issues),
        "location": result.location.model_dump(mode="json"),
    }


def build_case_facts(
    building_data: DigitalTwinMap,
    query: GraphQuery,
    visible: Sequence[Entity],
    edges: Sequence[Relation],
    scope_complete: bool,
) -> JsonObject:
    # List each source once. Show only the entities and links the question allows.
    sources: list[JsonObject] = []
    source_index: dict[str, int] = {}

    def refs(entries: Sequence[SourceCitation]) -> list[int]:
        identifiers = []
        for entry in entries:
            value = entry.model_dump(mode="json")
            key = json.dumps(value, sort_keys=True, ensure_ascii=False)
            if key not in source_index:
                source_index[key] = len(sources)
                sources.append(value)
            identifiers.append(source_index[key])
        return identifiers

    source_refs = refs(building_data.sources)
    entities = []
    for entity in visible:
        value = entity.model_dump(mode="json")
        entities.append(
            {
                "entity_id": entity.entity_id,
                "kind": entity.kind,
                "label": entity.label,
                "attributes": {
                    key: value["attributes"][key]
                    for key in query.selected_attribute_ids
                    if key in value["attributes"]
                },
                "source_refs": refs(entity.sources),
            }
        )
    relations = [
        {
            "relation_id": edge.relation_id,
            "kind": edge.kind,
            "from_entity_id": edge.from_entity_id,
            "to_entity_id": edge.to_entity_id,
            "source_refs": refs(edge.sources),
        }
        for edge in edges
    ]
    return {
        "map_data_as_of": building_data.data_as_of,
        "query_as_of": query.as_of,
        "max_map_age_ms": query.map_age_limit.max_age_ms,
        "max_depth": query.max_depth,
        "max_nodes": query.max_nodes,
        "requested_relation_types": list(query.relation_types),
        "requested_attribute_ids": list(query.selected_attribute_ids),
        "scope_complete": scope_complete,
        "map_source_refs": source_refs,
        "source_table": sources,
        "entities": entities,
        "relations": relations,
    }


def load_cases(repo: Path) -> tuple[list[Case], JsonObject]:
    from incident_platform.digital_twin.map_io import load_dt_map_json
    from incident_platform.digital_twin.query import get_map_identity, select_graph
    from incident_platform.evaluation.time_digital_twin_queries import load_sample_queries

    building_bytes = (repo / "digital_twin/seed/campus_buildings.json").read_bytes()
    case_bytes = (repo / "digital_twin/query_cases/campus_questions.json").read_bytes()
    if (
        hash_bytes(building_bytes) != BUILDING_DATA_SHA256
        or hash_bytes(case_bytes) != QUESTION_SET_SHA256
    ):
        raise ValueError("building data or question set bytes differ")
    building_data = load_dt_map_json(building_bytes)
    question_set = load_sample_queries(case_bytes)
    identity = get_map_identity(building_data)
    entity_ids = {entity.entity_id for entity in building_data.entities}
    if (
        len(question_set.cases) != 13
        or not ORDINARY.issubset({sample.case_id for sample in question_set.cases})
        or question_set.map_sha256 != BUILDING_DATA_SHA256
    ):
        raise ValueError("unexpected original question set")
    cases = []
    counts = {}
    for sample in question_set.cases:
        query = sample.query
        hidden = set(sample.hidden_entity_ids)
        if not hidden.issubset(entity_ids) or query.map_ref != identity:
            raise ValueError(f"unexpected scope or query identity for {sample.case_id}")
        visible_ids = entity_ids - hidden
        visible = sorted(
            (entity for entity in building_data.entities if entity.entity_id in visible_ids),
            key=lambda entity: entity.entity_id,
        )
        # Give both sides the same visible graph before applying the requested edge filters.
        edges = sorted(
            (
                edge
                for edge in building_data.relations
                if edge.from_entity_id in visible_ids and edge.to_entity_id in visible_ids
            ),
            key=lambda edge: edge.relation_id,
        )
        scope = SyntheticScope(
            GraphScope(
                allowed_query=query,
                # An absent target stays in scope so its absence can be checked.
                permitted_entity_ids=tuple(
                    sorted((entity_ids | {query.target_entity_id}) - hidden)
                ),
                permitted_relation_ids=tuple(edge.relation_id for edge in edges),
                permitted_relation_types=tuple(
                    sorted(set(query.relation_types) | {edge.kind for edge in edges})
                ),
                permitted_attribute_ids=query.selected_attribute_ids,
                scope_complete=sample.scope_complete,
            )
        )

        def execute_graph(query: GraphQuery = query, scope: SyntheticScope = scope) -> JsonObject:
            return select_answer_fields(select_graph(building_data, query, scope_provider=scope))

        case_id = sample.case_id
        counts[case_id] = {"json_entities": len(visible), "json_edges": len(edges)}
        cases.append(
            Case(
                case_id,
                _question(query),
                query.kind,
                query.target_entity_id,
                build_case_facts(building_data, query, visible, edges, sample.scope_complete),
                sample.expected.model_dump(mode="json"),
                execute_graph,
            )
        )

    from incident_platform.experiments.inputs.more_digital_twin_cases import build_more_cases

    expanded = build_more_cases(building_data, cases)
    for case in expanded:
        counts[case.case_id] = {
            "json_entities": len(case.json_data["entities"]),
            "json_edges": len(case.json_data["relations"]),
        }
    cases.extend(expanded)
    return cases, {
        "original_questions": 13,
        "supplemental_queries": len(expanded),
        "supplemental_reference": "independent SQLite check of the map links",
        "source": "campus_map_questions",
        "sample_maps": 1,
        "map_sha256": BUILDING_DATA_SHA256,
        "question_set_sha256": QUESTION_SET_SHA256,
        "map_entities": len(building_data.entities),
        "map_relations": len(building_data.relations),
        "expected_reference": "Expected results from the sample campus map questions.",
        "question_access": "same_allowed_map_data",
        "case_scope_counts": counts,
    }
