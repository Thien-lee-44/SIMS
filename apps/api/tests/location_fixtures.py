"""Transient owned topology sources; no operational authority or DEV content changes."""

import json

from raw_source_fixtures import Environment as RawEnvironment
from sop_engine_fixtures import definition
from sop_fixtures import Doc
from state_fixtures import initial_state
from test_digital_twin_context import _environment
from test_digital_twin_snapshot import _document

from incident_platform.digital_twin.query_model import GraphScope
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    raw_context_reference,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import (
    SopSourceRefV2,
    load_sop_definition_v2,
    sop_reference_v2,
)
from incident_platform.sop.location_models import (
    EvaluationRefV2,
    RawContextClaimV2,
    RawEvaluationRefV2,
    RawSopEvaluationV2,
    RawSourceSelectionV2,
    SopEvaluationV2,
    StateContextClaimV2,
    StateSourceSelectionV2,
)
from incident_platform.sop.location_services import RawSourceServiceV2, StateSourceServiceV2
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import StateBinding, bind_incident_state


def location_definition() -> Doc:
    document = definition()
    document["schema_version"] = "2.0.0"
    step = document["steps"][0]
    step["requirements"] = [
        {
            "requirement_id": "location",
            "kind": "context",
            "question": "Owned topology?",
            "required_by": "Topology review only",
            "mandatory": True,
            "value_type": {"kind": "enum", "allowed_values": ["room-1", "room-2"]},
            "source_specs": [{"kind": "dt_location", "entity_id": "asset-1"}],
            "candidate_source_or_tool_ids": [],
        }
    ]
    step["applicability"] = {"op": "literal", "value": True}
    step["transitions"] = []
    return document


class Owners:
    def __init__(self, sop: Doc, state: Doc) -> None:
        self.sop = json.dumps(sop).encode()
        self.state = json.dumps(state).encode()
        self.evidence: dict[str, bytes] = {}
        self.evaluations: dict[str, bytes] = {}

    def sop_json(self, reference: SopSourceRefV2) -> bytes | None:
        return self.sop

    def state_json(self, binding: StateBinding) -> bytes | None:
        return self.state

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self.evidence.get(reference.evidence_id)

    def evaluation_json(self, reference: RawEvaluationRefV2 | EvaluationRefV2) -> bytes | None:
        return self.evaluations.get(reference.evaluation_id)


class Environment:
    def __init__(
        self,
        *,
        document: Doc | None = None,
        sop: Doc | None = None,
        records: list[Doc] | None = None,
        complete: bool = True,
        **overrides: object,
    ) -> None:
        snapshot = _document() if document is None else document
        state = dump_incident_state(initial_state())
        records = [] if records is None else records
        state["evidence_refs"] = [
            {"run_id": state["run_id"], "evidence_id": r["evidence_id"]} for r in records
        ]
        self.owner = Owners(location_definition() if sop is None else sop, state)
        self.owner.evidence = {r["evidence_id"]: json.dumps(r).encode() for r in records}
        self.state_env = _environment(
            snapshot, complete=complete, state=bind_incident_state(state), **overrides
        )
        self.state_env.sources.state = state
        self.raw_env = RawEnvironment(snapshot=snapshot, records=records)
        self.query = self.state_env.query.to_graph_query()
        self.raw_request = RawContextQuery(scope=self.raw_env.scope, query=self.query)
        grant = RawContextPermission(
            decision_id="location-read",
            policy_id="synthetic-read",
            policy_version="r1",
            request=self.raw_request,
            access=GraphScope(
                bound_query=self.query,
                permitted_entity_ids=tuple(e.entity_id for e in self.state_env.snapshot.entities),
                permitted_relation_ids=tuple(
                    r.relation_id for r in self.state_env.snapshot.relations
                ),
                permitted_relation_types=("contains", "located_in", "connected_to", "depends_on"),
                permitted_attribute_ids=("sample", "another"),
                scope_complete=complete,
            ),
        )
        self.raw_env.policy.current = self.raw_env.policy.historical = grant
        raw_context = self.raw_env.contexts.retrieve(self.raw_request)
        self.raw_env.sources.contexts[raw_context.context_id] = (
            raw_context.model_dump_json().encode()
        )
        state_context = self.state_env.service.retrieve(self.state_env.query)
        state_ref = self.state_env.sources.retain(state_context)
        source = sop_reference_v2(load_sop_definition_v2(self.owner.sop))
        self.raw_selection = RawSourceSelectionV2(
            scope=self.raw_env.scope,
            sop=source,
            step_ids=("step-a",),
            contexts=(
                RawContextClaimV2(context=raw_context_reference(raw_context), query=self.query),
            ),
        )
        self.state_selection = StateSourceSelectionV2(
            state=bind_incident_state(state),
            sop=source,
            step_ids=("step-a",),
            evidence_sources=tuple(
                {
                    "schema_id": "evidence_record",
                    "schema_version": r["schema_version"],
                    "run_id": state["run_id"],
                    "evidence_id": r["evidence_id"],
                }
                for r in records
            ),
            contexts=(StateContextClaimV2(context=state_ref, query=self.query),),
        )
        self.raw = RawSourceServiceV2(
            evidence=self.raw_env.evidence, sources=self.owner, contexts=self.raw_env.contexts
        )
        self.state = StateSourceServiceV2(sources=self.owner, contexts=self.state_env.service)

    def evaluate(self, representation: str) -> RawSopEvaluationV2 | SopEvaluationV2:
        if representation == "raw":
            return self.raw.evaluate("evaluation", self.raw_selection)
        return self.state.evaluate("evaluation", self.state_selection)
