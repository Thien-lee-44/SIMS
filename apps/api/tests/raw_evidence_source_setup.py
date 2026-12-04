"""Independent in-memory readers for tests of raw incident evidence."""

import json
from dataclasses import asdict

from sop_definition_test_data import Doc
from sop_evaluation_test_setup import definition, evidence
from test_sop_use_of_digital_twin import graph

from incident_platform.contracts.artifact_references import SopSourceRef
from incident_platform.contracts.raw_evidence import (
    RawSelectionKey,
    SelectedEvidence,
    bind_raw_evidence,
)
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, MapIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawContextService,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.raw_evaluation import (
    RawSopEvaluationRef,
    RawSourceSelection,
    RawSourceService,
    raw_evaluation_reference,
)


class MemoryEvidenceReader:
    def __init__(self, records: list[Doc] | None = None) -> None:
        self.key = RawSelectionKey(
            run_id="raw-run",
            incident_id="raw-incident",
            selection_id="all-delivered",
            selection_policy_id="ingestion-complete",
        )
        originals = [evidence({"samples": [{"flag": True}]})] if records is None else records
        # The test ingestion service saves these normalized record bytes.
        self.records = tuple(
            json.dumps(dump_evidence(load_evidence_json(json.dumps(r)))).encode() for r in originals
        )
        self.denied = False

    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        if self.denied or key != self.key:
            return None
        return SelectedEvidence(self.key, self.records)


class Sources:
    def __init__(self, sop: Doc | None = None, building_map: Doc | None = None) -> None:
        self.sop = json.dumps(definition() if sop is None else sop).encode()
        self.map_bytes = json.dumps(graph() if building_map is None else building_map).encode()
        self.contexts: dict[str, bytes] = {}
        self.evaluations: dict[str, bytes] = {}

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.sop

    def map_json(self, identity: MapIdentity) -> bytes | None:
        return self.map_bytes

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        return self.contexts.get(reference.context_id)

    def evaluation_json(self, reference: RawSopEvaluationRef) -> bytes | None:
        return self.evaluations.get(reference.evaluation_id)


class Policy:
    def __init__(self) -> None:
        self.current: RawContextPermission | None = None
        self.historical: RawContextPermission | None = None

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        return self.current

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        return self.historical


class Environment:
    def __init__(
        self,
        *,
        records: list[Doc] | None = None,
        sop: Doc | None = None,
        building_map: Doc | None = None,
    ) -> None:
        self.evidence = MemoryEvidenceReader(records)
        self.scope = bind_raw_evidence(self.evidence.key, self.evidence)
        self.sources = Sources(sop, building_map)
        self.policy = Policy()
        self.contexts = RawContextService(
            evidence=self.evidence,
            sources=self.sources,
            policy=self.policy,
            clock=lambda: "2026-10-24T03:00:10Z",
            new_context_id=lambda: "raw-context",
        )
        self.service = RawSourceService(
            evidence=self.evidence, sources=self.sources, contexts=self.contexts
        )
        source = load_sop_definition_json(self.sources.sop)
        self.selection = RawSourceSelection(
            scope=self.scope,
            sop=SopSourceRef.model_validate(
                {
                    "schema_id": "sop_definition",
                    "sop_id": source.sop_id,
                    "step_set": source.step_set,
                    "artifact_hash": asdict(hash_sop_definition(source)),
                }
            ),
            step_ids=("step-a",),
            contexts=(),
        )

    def context(self, *, complete: bool = True, max_age_ms: int = 20000) -> RawDtContextRef:
        building_map = load_dt_map_json(self.sources.map_bytes)
        query = GraphQuery.model_validate(
            {
                "query_id": "raw-query",
                "map_ref": get_map_identity(building_map),
                "kind": "relations",
                "target_entity_id": "asset-1",
                "relation_types": ("connected_to",),
                "selected_attribute_ids": ("sample", "another"),
                "max_depth": 1,
                "max_nodes": 100,
                "as_of": "2026-10-24T03:00:10Z",
                "map_age_limit": {
                    "policy_id": "map_age_for_reports",
                    "max_age_ms": max_age_ms,
                },
            }
        )
        request = RawContextQuery(scope=self.scope, query=query)
        grant = RawContextPermission(
            decision_id="raw-decision",
            policy_id="raw-read",
            request=request,
            access=GraphScope(
                allowed_query=query,
                permitted_entity_ids=tuple(e.entity_id for e in building_map.entities),
                permitted_relation_ids=tuple(r.relation_id for r in building_map.relations),
                permitted_relation_types=("connected_to",),
                permitted_attribute_ids=("sample", "another", "absent"),
                scope_complete=complete,
            ),
        )
        self.policy.current = self.policy.historical = grant
        result = self.contexts.retrieve(request)
        self.sources.contexts[result.context_id] = result.model_dump_json().encode()
        ref = raw_context_reference(result)
        self.selection = RawSourceSelection.model_validate(
            {**self.selection.model_dump(), "contexts": (ref,)}
        )
        return ref

    def evaluation(self) -> RawSopEvaluationRef:
        result = self.service.evaluate("raw-evaluation", self.selection)
        self.sources.evaluations[result.evaluation_id] = result.model_dump_json().encode()
        return raw_evaluation_reference(result)
