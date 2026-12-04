"""Interface/data-flow checks, not model benchmark outcomes or expected wins."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from incident_platform.experiments.digital_twin.common import JsonObject
from incident_platform.experiments.digital_twin.context_data import (
    document_rows,
    public_building,
    raw_fact_catalog,
)
from incident_platform.experiments.digital_twin.contexts import METHODS, create_context
from incident_platform.experiments.digital_twin.dense_model import (
    EMBEDDING_DIMENSION,
    Float32Array,
    ensure_model,
)
from incident_platform.experiments.digital_twin.native_context import TypedContext
from incident_platform.experiments.digital_twin.query_context import (
    SPARQLContext,
    SQLContext,
    _rdf_graph,
    _safe_sparql,
)
from incident_platform.experiments.digital_twin.retrieval_context import _INDEX_CACHE, RAGContext


def tiny_building() -> JsonObject:
    def entity(
        identity: str, kind: str, label: str | None = None, **attributes: object
    ) -> JsonObject:
        return {
            "entity_id": identity,
            "kind": kind,
            "label": label or identity,
            "attributes": attributes,
            "sources": ["research-test-data"],
        }

    entities = [
        entity("B", "building"),
        entity("F", "area"),
        entity("R1", "room"),
        entity("R2", "room"),
        entity("AHU", "asset", equipment_type="air_handler"),
        entity("BR1", "asset", "Supply branch east", equipment_type="branch"),
        entity("BR2", "asset", "Supply branch east", equipment_type="branch"),
        entity("V1", "device", equipment_type="vav"),
        entity("V2", "device", equipment_type="vav"),
        entity("T1A", "sensor", measurement="temperature", unit="C"),
        entity("T1B", "sensor", measurement="temperature", unit="C"),
        entity("FS1", "sensor", measurement="airflow", unit="m3/s"),
        entity("SM1", "sensor", measurement="smoke", unit="binary"),
    ]
    edges = [
        ("contains", "B", "F"),
        ("contains", "F", "R1"),
        ("contains", "F", "R2"),
        ("depends_on", "BR1", "AHU"),
        ("depends_on", "BR2", "BR1"),
        ("depends_on", "V1", "BR1"),
        ("depends_on", "V2", "BR2"),
        ("located_in", "V1", "R1"),
        ("located_in", "V2", "R2"),
        ("located_in", "T1A", "R1"),
        ("located_in", "T1B", "R1"),
        ("located_in", "FS1", "R1"),
        ("located_in", "SM1", "R1"),
        ("connected_to", "T1A", "V1"),
    ]
    relations = [
        {
            "relation_id": f"E{i}",
            "kind": kind,
            "from_entity_id": source,
            "to_entity_id": target,
            "sources": ["research-test-data"],
        }
        for i, (kind, source, target) in enumerate(edges)
    ]
    return {
        "building_id": "B",
        "label": "Test building",
        "room_count": 2,
        "layout_group": "heldout",
        "data_as_of": "2026-01-01T00:00:00Z",
        "scope_complete": True,
        "entities": entities,
        "relations": relations,
        "forbidden_label": "never expose this",
    }


CASE: JsonObject = {
    "as_of": "2026-01-01T00:05:00Z",
    "split": "evaluation",
    "group": "hidden-group",
    "answer": "never expose this",
    "extra_readings": [{"value": 99, "available_seconds": 500}],
}


class FixedEncoder:
    """Repeatable vectors used only under unittest.mock, never a benchmark fallback."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], *, batch_size: int = 16) -> Float32Array:
        self.calls.append(list(texts))
        result = np.zeros((len(texts), EMBEDDING_DIMENSION), dtype=np.float32)
        for row, value in enumerate(texts):
            result[row, 0] = 1
            result[row, 1] = value.lower().count("temperature")
            result[row, 2] = value.lower().count("airflow")
        return result / np.linalg.norm(result, axis=1, keepdims=True)

    def stats(self) -> JsonObject:
        return {"test_double": True}


class ContextFactsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.building = tiny_building()
        self.temp = tempfile.TemporaryDirectory()
        self.cache = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_flat_json_is_lossless_and_excludes_hidden_metadata(self) -> None:
        initial = create_context("flat_json", self.building, CASE, self.cache).initial_context()
        data = initial["data"]
        self.assertEqual(
            [dict(zip(data["entity_columns"], row)) for row in data["entities"]],
            self.building["entities"],
        )
        self.assertEqual(
            [dict(zip(data["relation_columns"], row)) for row in data["relations"]],
            self.building["relations"],
        )
        serialized = json.dumps(initial)
        for hidden in (
            "never expose this",
            "evaluation",
            "hidden-group",
            "extra_readings",
            "heldout",
        ):
            self.assertNotIn(hidden, serialized)
        self.assertEqual(
            set(initial["visible_entity_ids"]), {e["entity_id"] for e in self.building["entities"]}
        )

    def test_off_has_no_graph_or_metadata(self) -> None:
        context = create_context("dt_off", self.building, CASE, self.cache)
        self.assertEqual(context.initial_context()["source_refs"], [])
        self.assertEqual(context.initial_context()["visible_entity_ids"], [])
        self.assertNotIn("metadata", context.initial_context())
        with self.assertRaises(ValueError):
            context.lookup({"query": "R1"})

    def test_all_raw_facts_have_source_refs_and_text_presence(self) -> None:
        public = public_building(self.building)
        catalog = raw_fact_catalog(public)
        documents = document_rows(public)
        refs = {ref for doc in documents for ref in doc["source_refs"]}
        self.assertEqual(refs, set(catalog))
        whole_text = "\n".join(doc["text"] for doc in documents)
        for relation in self.building["relations"]:
            self.assertIn(
                f"{relation['from_entity_id']} {relation['kind']} {relation['to_entity_id']}",
                whole_text,
            )

    def test_stale_future_and_incomplete_metadata_are_shared(self) -> None:
        encoder = FixedEncoder()
        for mutation, expected in (
            ({"data_as_of": "2025-12-31T22:00:00Z"}, "stale"),
            ({"data_as_of": "2026-01-01T01:00:00Z"}, "unresolved"),
            ({"scope_complete": False}, "unresolved"),
        ):
            building = {**self.building, **mutation}
            with patch(
                "incident_platform.experiments.digital_twin.retrieval_context.get_encoder",
                return_value=encoder,
            ):
                contexts = [
                    create_context(method, building, CASE, self.cache)
                    for method in ("typed_dt", "sql", "text_rag")
                ]
            requests = [
                {"operation": "location", "target_id": "SM1"},
                {"query": "SELECT entity_id FROM entities WHERE entity_id='SM1'"},
                {"query": "SM1", "top_k": 64},
            ]
            for context, request in zip(contexts, requests):
                with self.subTest(method=type(context).__name__, expected=expected):
                    self.assertEqual(context.lookup(request)["status"], expected)

    def test_no_dense_assets_means_explicit_failure(self) -> None:
        with self.assertRaisesRegex(ValueError, "prepare"):
            ensure_model(self.cache)
        self.assertEqual(len(METHODS), 6)


class NativeContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.building = tiny_building()

    def test_location_calls_actual_native_selector(self) -> None:
        from incident_platform.experiments.digital_twin import native_context

        original = native_context.select_graph
        context = TypedContext(self.building, CASE)
        with patch.object(native_context, "select_graph", wraps=original) as selector:
            result = context.lookup({"operation": "location", "target_id": "T1A"})
        self.assertEqual(selector.call_count, 1)
        self.assertEqual(result["data"]["location"], {"status": "resolved", "entity_id": "R1"})
        self.assertIn("entity:T1A", result["source_refs"])
        self.assertIn("R1", result["visible_entity_ids"])
        self.assertEqual(result["data"]["raw_attributes"]["T1A"]["measurement"], "temperature")

    def test_ambiguous_location_is_not_silently_chosen(self) -> None:
        self.building["relations"].append(
            {
                "relation_id": "AMB",
                "kind": "located_in",
                "from_entity_id": "SM1",
                "to_entity_id": "R2",
                "sources": ["research-test-data"],
            }
        )
        result = TypedContext(self.building, CASE).lookup(
            {"operation": "location", "target_id": "SM1"}
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["data"]["location"], {"status": "ambiguous"})
        self.assertTrue(
            any(issue["code"] == "AMBIGUOUS_LOCATION" for issue in result["data"]["issues"])
        )

    def test_reverse_dependencies_reach_all_room_branches(self) -> None:
        context = TypedContext(self.building, CASE)
        result = context.lookup({"operation": "affected_rooms", "target_id": "AHU", "max_depth": 6})
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["data"]["monitor_room_ids"], ["R1", "R2"])
        self.assertGreater(context.stats()["native_select_graph_calls"], 1)
        # Starting downstream never walks back to a sibling through the AHU.
        result = context.lookup({"operation": "affected_rooms", "target_id": "V1", "max_depth": 6})
        self.assertEqual(result["data"]["monitor_room_ids"], ["R1"])

    def test_depth_cap_is_explicit(self) -> None:
        result = TypedContext(self.building, CASE).lookup(
            {"operation": "affected_rooms", "target_id": "AHU", "max_depth": 0}
        )
        self.assertTrue(result["partial"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["data"]["monitor_room_ids"], [])

    def test_partial_result_keeps_stale_source_status(self) -> None:
        self.building["data_as_of"] = "2025-12-31T22:00:00Z"
        result = TypedContext(self.building, CASE).lookup(
            {"operation": "affected_rooms", "target_id": "AHU", "max_depth": 0}
        )
        self.assertTrue(result["partial"])
        self.assertEqual(result["status"], "stale")
        self.assertEqual(result["metadata"]["source_age_seconds"], 7500)

    def test_permission_is_enforced_by_native_core(self) -> None:
        result = TypedContext(self.building, CASE, {"allowed_entity_ids": ["R1"]}).lookup(
            {"operation": "location", "target_id": "SM1"}
        )
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(result["visible_entity_ids"], [])
        self.assertIn("DT_PERMISSION_DENIED", json.dumps(result))

    def test_name_search_retains_ambiguity_and_sensor_lookup_is_complete(self) -> None:
        context = TypedContext(self.building, CASE)
        result = context.lookup({"operation": "find_entities", "query": "Supply branch east"})
        self.assertEqual({e["entity_id"] for e in result["data"]["matches"]}, {"BR1", "BR2"})
        result = context.lookup({"operation": "sensors_in_room", "target_id": "R1"})
        self.assertEqual(
            {e["entity_id"] for e in result["data"]["sensors"]}, {"T1A", "T1B", "FS1", "SM1"}
        )


class SQLContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = SQLContext(tiny_building(), CASE)

    def test_recursive_cte_matches_independent_test_data(self) -> None:
        query = self.context.tool_help()["examples"][2]["query"]
        result = self.context.lookup({"query": query, "parameters": {"id": "AHU"}})
        self.assertEqual({row[0] for row in result["data"]["rows"]}, {"R1", "R2"})
        self.assertEqual(set(result["visible_entity_ids"]), {"R1", "R2"})

    def test_sql_facts_and_typed_attribute_match(self) -> None:
        result = self.context.lookup(
            {
                "query": "SELECT value_text FROM attributes WHERE entity_id='T1A' AND name='measurement'"
            }
        )
        self.assertEqual(result["data"]["rows"], [["temperature"]])
        result = self.context.lookup({"query": "SELECT count(*) FROM entities"})
        self.assertEqual(result["data"]["rows"], [[len(tiny_building()["entities"])]])

    def test_readonly_and_resource_guards(self) -> None:
        for query in (
            "DROP TABLE entities",
            "ATTACH DATABASE '/tmp/out' AS x",
            "SELECT load_extension('x')",
            "SELECT randomblob(1000000000)",
            "SELECT * FROM sqlite_master",
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.context.lookup({"query": query})
        result = self.context.lookup(
            {"query": "SELECT entity_id FROM entities ORDER BY entity_id", "limit": 2}
        )
        self.assertTrue(result["partial"])
        self.assertEqual(len(result["data"]["rows"]), 2)

    def test_unbounded_recursive_work_times_out(self) -> None:
        context = SQLContext(tiny_building(), CASE, {"query_timeout_seconds": 0.01})
        with self.assertRaisesRegex(ValueError, "interrupted"):
            context.lookup(
                {
                    "query": "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT sum(x) FROM n"
                }
            )

    def test_aggregated_identifiers_stay_visible(self) -> None:
        result = self.context.lookup(
            {"query": "SELECT json_group_array(entity_id) FROM entities WHERE kind='room'"}
        )
        self.assertEqual(result["visible_entity_ids"], ["R1", "R2"])
        result = self.context.lookup(
            {"query": "SELECT group_concat(entity_id) FROM entities WHERE kind='room'"}
        )
        self.assertEqual(result["visible_entity_ids"], ["R1", "R2"])

    def test_close_is_idempotent(self) -> None:
        self.assertGreater(self.context.stats()["index_cpu_seconds"], 0)
        self.assertIsNone(self.context.stats()["incremental_update_cpu_seconds"])
        self.context.close()
        self.context.close()
        self.assertIsNone(self.context.connection)


class SPARQLContextTests(unittest.TestCase):
    def test_property_path_returns_same_rooms(self) -> None:
        context = SPARQLContext(tiny_building(), CASE)
        query = "SELECT DISTINCT ?room WHERE { e:AHU (^s:depends_on)*/s:located_in ?room . ?room s:kind 'room' } ORDER BY ?room"
        result = context.lookup({"query": query})
        self.assertEqual(result["data"]["rows"], [["R1"], ["R2"]])
        self.assertEqual(result["visible_entity_ids"], ["R1", "R2"])

    def test_network_and_updates_are_rejected_by_parser(self) -> None:
        for query in (
            "SELECT * WHERE { SERVICE <http://invalid.example/sparql> { ?s ?p ?o } }",
            "SELECT * FROM <http://invalid.example/graph> WHERE { ?s ?p ?o }",
            "ASK { ?s ?p ?o }",
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                _safe_sparql(query)

    def test_rdf_retains_every_relation_record_and_attribute(self) -> None:
        from rdflib import Literal, Namespace

        graph = _rdf_graph(tiny_building())
        s = Namespace("urn:sims:")
        self.assertEqual(
            len(list(graph.triples((None, s.relation_id, None)))), len(tiny_building()["relations"])
        )
        self.assertIn(
            (
                Namespace("urn:sims:entity:").T1A,
                Namespace("urn:sims:attribute:").measurement,
                Literal("temperature"),
            ),
            graph,
        )

    def test_worker_timeout_is_explicit(self) -> None:
        context = SPARQLContext(tiny_building(), CASE, {"query_timeout_seconds": 0.001})
        with self.assertRaisesRegex(ValueError, "timeout"):
            context.lookup({"query": "SELECT ?s ?p ?o WHERE { ?s ?p ?o }"})
        self.assertIsNone(context.stats()["child_cpu_seconds"])
        self.assertFalse(context.stats()["child_cpu_complete"])
        self.assertGreater(context.stats()["child_cpu_recorded_seconds"], 0)

    def test_worker_is_reused_and_closed(self) -> None:
        context = SPARQLContext(tiny_building(), CASE)
        process = context.process
        before = context.stats()
        self.assertGreater(before["child_index_cpu_seconds"], 0)
        self.assertEqual(before["child_query_cpu_seconds"], 0)
        context.lookup({"query": "SELECT ?id WHERE { ?id s:kind 'room' }"})
        first = context.stats()
        context.lookup({"query": "SELECT ?id WHERE { ?id s:kind 'sensor' }"})
        second = context.stats()
        self.assertGreater(first["child_cpu_seconds"], before["child_cpu_seconds"])
        self.assertGreater(second["child_query_cpu_seconds"], first["child_query_cpu_seconds"])
        self.assertGreaterEqual(
            second["child_cpu_seconds"],
            second["child_index_cpu_seconds"] + second["child_query_cpu_seconds"],
        )
        self.assertAlmostEqual(
            second["index_cpu_seconds"],
            second["index_parent_cpu_seconds"] + second["index_child_cpu_seconds"],
        )
        self.assertEqual(first["child_index_cpu_seconds"], second["child_index_cpu_seconds"])
        self.assertIs(context.process, process)
        context.close()
        context.close()
        self.assertFalse(process.is_alive())

    def test_query_error_still_records_worker_cpu(self) -> None:
        context = SPARQLContext(tiny_building(), CASE)
        try:
            with self.assertRaisesRegex(ValueError, "Only read-only"):
                context.lookup({"query": "ASK { ?s ?p ?o }"})
            self.assertTrue(context.stats()["child_cpu_complete"])
            self.assertGreater(context.stats()["child_query_cpu_seconds"], 0)
        finally:
            context.close()

    def test_stale_source_stays_visible_after_property_path(self) -> None:
        building = tiny_building()
        building["data_as_of"] = "2025-12-31T22:00:00Z"
        context = SPARQLContext(building, CASE)
        try:
            result = context.lookup({"query": "SELECT ?room WHERE { e:SM1 s:located_in ?room }"})
            self.assertEqual(result["status"], "stale")
            self.assertEqual(result["data"]["rows"], [["R1"]])
        finally:
            context.close()


class HybridContextTests(unittest.TestCase):
    def setUp(self) -> None:
        _INDEX_CACHE.clear()
        self.encoder = FixedEncoder()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def test_hybrid_uses_dense_lexical_and_exact_identity(self) -> None:
        with patch(
            "incident_platform.experiments.digital_twin.retrieval_context.get_encoder",
            return_value=self.encoder,
        ):
            context = RAGContext(tiny_building(), CASE, Path(self.temp.name))
        result = context.lookup({"query": "T1A temperature sensor", "top_k": 3})
        first = result["data"]["documents"][0]
        self.assertEqual(first["document_id"], "entity:T1A")
        self.assertGreater(first["scores"]["dense_cosine"], 0)
        self.assertGreater(first["scores"]["bm25"], 0)
        self.assertEqual(first["scores"]["exact_id"], 2)
        self.assertEqual(len(self.encoder.calls), 2)

    def test_time_only_changes_reuse_index_without_reembedding(self) -> None:
        with patch(
            "incident_platform.experiments.digital_twin.retrieval_context.get_encoder",
            return_value=self.encoder,
        ):
            first = RAGContext(tiny_building(), CASE, Path(self.temp.name))
            building = tiny_building()
            building["data_as_of"] = "2025-12-31T22:00:00Z"
            second = RAGContext(building, CASE, Path(self.temp.name))
        self.assertIs(first.index, second.index)
        self.assertEqual(len(self.encoder.calls), 1)
        self.assertTrue(second.stats()["index_cache_hit"])
        self.assertEqual(second.lookup({"query": "SM1"})["status"], "stale")

    def test_relation_change_only_changes_affected_document_hashes(self) -> None:
        building = tiny_building()
        before = {d["document_id"]: d["content_sha256"] for d in document_rows(building)}
        building["relations"].append(
            {
                "relation_id": "NEW",
                "kind": "located_in",
                "from_entity_id": "SM1",
                "to_entity_id": "R2",
                "sources": ["research-test-data"],
            }
        )
        after = {d["document_id"]: d["content_sha256"] for d in document_rows(building)}
        self.assertEqual(
            {key for key in before if before[key] != after[key]}, {"entity:SM1", "entity:R2"}
        )

    def test_paginated_retrieval_can_expose_all_facts(self) -> None:
        with patch(
            "incident_platform.experiments.digital_twin.retrieval_context.get_encoder",
            return_value=self.encoder,
        ):
            context = RAGContext(tiny_building(), CASE, Path(self.temp.name))
        refs = set()
        for offset in range(0, len(context.index.documents), 4):
            result = context.lookup({"query": "building entities", "top_k": 4, "offset": offset})
            refs.update(result["source_refs"])
        self.assertTrue(set(raw_fact_catalog(tiny_building())) <= refs)


class CoreIntegrityTests(unittest.TestCase):
    def test_installed_core_matches_benchmark_sources(self) -> None:
        from incident_platform.digital_twin import map_io

        root = Path(__file__).resolve().parents[5]
        source_root = Path(map_io.__file__).resolve().parents[2]
        manifest = json.loads(
            (root / "evaluation/digital_twin/core_sources.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            manifest["benchmark_source_commit"], "15396d3df2c292c861c0069bd779f76d42eb147b"
        )
        self.assertEqual(len(manifest["files"]), 19)
        for item in manifest["files"]:
            self.assertGreater(item["bytes"], 0)
            path = source_root / item["path"]
            content = path.read_bytes()
            self.assertEqual(len(content), item["bytes"])
            self.assertEqual(hashlib.sha256(content).hexdigest(), item["sha256"])


if __name__ == "__main__":
    unittest.main()
