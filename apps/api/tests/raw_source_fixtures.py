"""Independent in-memory raw source owners for non-operational service tests."""

import json
from dataclasses import asdict

from sop_engine_fixtures import definition, evidence
from sop_fixtures import Doc
from test_sop_dt_adapter import graph

from incident_platform.contracts.artifact_references import SopSourceRef
from incident_platform.contracts.raw_evidence import (
    OwnedEvidenceSelection,
    RawSelectionKey,
    bind_raw_evidence,
)
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.query import snapshot_identity
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, SnapshotIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawContextService,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.raw_sources import (
    RawSopEvaluationRef,
    RawSourceSelection,
    RawSourceService,
    raw_evaluation_reference,
)


class EvidenceOwner:
    def __init__(self, records: list[Doc] | None = None) -> None:
        self.key = RawSelectionKey(
            run_id="raw-run",
            incident_id="raw-incident",
            selection_id="all-delivered",
            selection_policy_id="ingestion-complete",
            selection_policy_version="r1",
        )
        originals = [evidence({"samples": [{"flag": True}]})] if records is None else records
        # These bytes represent actual normalized records retained by this test ingestion owner.
        self.records = tuple(
            json.dumps(dump_evidence(load_evidence_json(json.dumps(r)))).encode() for r in originals
        )
        self.denied = False

    def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection | None:
        if self.denied or key != self.key:
            return None
        return OwnedEvidenceSelection(self.key, self.records)


class Sources:
    def __init__(self, sop: Doc | None = None, snapshot: Doc | None = None) -> None:
        self.sop = json.dumps(definition() if sop is None else sop).encode()
        self.snapshot = json.dumps(graph() if snapshot is None else snapshot).encode()
        self.contexts: dict[str, bytes] = {}
        self.evaluations: dict[str, bytes] = {}

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self.sop

    def snapshot_json(self, identity: SnapshotIdentity) -> bytes | None:
        return self.snapshot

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
        snapshot: Doc | None = None,
    ) -> None:
        self.evidence = EvidenceOwner(records)
        self.scope = bind_raw_evidence(self.evidence.key, self.evidence)
        self.sources = Sources(sop, snapshot)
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
                    "schema_version": "1.0.0",
                    "sop_id": source.sop_id,
                    "sop_data_version": source.sop_data_version,
                    "artifact_hash": asdict(hash_sop_definition(source)),
                }
            ),
            step_ids=("step-a",),
            contexts=(),
        )

    def context(self, *, complete: bool = True, max_age_ms: int = 20000) -> RawDtContextRef:
        snapshot = load_dt_snapshot_json(self.sources.snapshot)
        query = GraphQuery.model_validate(
            {
                "query_id": "raw-query",
                "snapshot": snapshot_identity(snapshot),
                "kind": "relations",
                "target_entity_id": "asset-1",
                "relation_types": ("connected_to",),
                "selected_attribute_ids": ("sample", "another"),
                "max_depth": 1,
                "max_nodes": 100,
                "as_of": "2026-10-24T03:00:10Z",
                "freshness_policy": {
                    "policy_id": "raw-fresh",
                    "policy_version": "r1",
                    "max_age_ms": max_age_ms,
                },
            }
        )
        request = RawContextQuery(scope=self.scope, query=query)
        grant = RawContextPermission(
            decision_id="raw-decision",
            policy_id="raw-read",
            policy_version="r1",
            request=request,
            access=GraphScope(
                bound_query=query,
                permitted_entity_ids=tuple(e.entity_id for e in snapshot.entities),
                permitted_relation_ids=tuple(r.relation_id for r in snapshot.relations),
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
