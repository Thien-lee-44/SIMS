"""Provide example location links for operating procedure tests."""

import json

from incident_state_test_data import initial_state
from raw_evidence_source_setup import Environment as RawEnvironment
from sop_definition_test_data import Doc
from sop_evaluation_test_setup import definition
from test_digital_twin_context import _environment
from test_saved_digital_twin_map import _document

from incident_platform.digital_twin.query_model import GraphScope
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    raw_context_reference,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import (
    CASE_PROCEDURE_KIND,
    CaseProcedureRef,
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.location_evaluation import RawCaseSopService, StateCaseSopService
from incident_platform.sop.location_models import (
    RawCaseContextClaim,
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    RawCaseSourceSelection,
    StateCaseContextClaim,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
    StateCaseSourceSelection,
)
from incident_platform.state import dump_incident_state
from incident_platform.state.binding import StateBinding, bind_incident_state


def case_procedure() -> Doc:
    document = definition()
    document["schema_id"] = CASE_PROCEDURE_KIND
    document["step_set"] = "location_questions"
    return document


def location_definition() -> Doc:
    document = case_procedure()
    step = document["steps"][0]
    step["requirements"] = [
        {
            "requirement_id": "location",
            "kind": "context",
            "question": "Which room is the asset in?",
            "required_by": "The procedure needs the asset location.",
            "mandatory": True,
            "value_type": {"kind": "enum", "allowed_values": ["room-1", "room-2"]},
            "source_specs": [{"kind": "dt_location", "entity_id": "asset-1"}],
            "candidate_source_or_tool_ids": [],
        }
    ]
    step["applicability"] = {"op": "literal", "value": True}
    step["transitions"] = []
    return document


class MemoryProcedureSources:
    def __init__(self, sop: Doc, state: Doc) -> None:
        self.sop = json.dumps(sop).encode()
        self.state = json.dumps(state).encode()
        self.evidence: dict[str, bytes] = {}
        self.evaluations: dict[str, bytes] = {}

    def sop_json(self, reference: CaseProcedureRef) -> bytes | None:
        return self.sop

    def state_json(self, binding: StateBinding) -> bytes | None:
        return self.state

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self.evidence.get(reference.evidence_id)

    def evaluation_json(self, reference: RawCaseEvaluationRef | StateCaseEvaluationRef) -> bytes | None:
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
        building_map = _document() if document is None else document
        state = dump_incident_state(initial_state())
        records = [] if records is None else records
        state["evidence_refs"] = [
            {"run_id": state["run_id"], "evidence_id": r["evidence_id"]} for r in records
        ]
        self.source_reader = MemoryProcedureSources(location_definition() if sop is None else sop, state)
        self.source_reader.evidence = {r["evidence_id"]: json.dumps(r).encode() for r in records}
        self.state_env = _environment(
            building_map, complete=complete, state=bind_incident_state(state), **overrides
        )
        self.state_env.sources.state = state
        self.raw_env = RawEnvironment(building_map=building_map, records=records)
        self.query = self.state_env.query.to_graph_query()
        self.raw_request = RawContextQuery(scope=self.raw_env.scope, query=self.query)
        grant = RawContextPermission(
            decision_id="location-read",
            policy_id="synthetic-read",
            request=self.raw_request,
            access=GraphScope(
                allowed_query=self.query,
                permitted_entity_ids=tuple(e.entity_id for e in self.state_env.building_map.entities),
                permitted_relation_ids=tuple(
                    r.relation_id for r in self.state_env.building_map.relations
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
        state_ref = self.state_env.sources.save_context(state_context)
        source = case_procedure_reference(load_case_source_procedure(self.source_reader.sop))
        self.raw_selection = RawCaseSourceSelection(
            scope=self.raw_env.scope,
            sop=source,
            step_ids=("step-a",),
            contexts=(
                RawCaseContextClaim(context=raw_context_reference(raw_context), query=self.query),
            ),
        )
        self.state_selection = StateCaseSourceSelection(
            state=bind_incident_state(state),
            sop=source,
            step_ids=("step-a",),
            evidence_sources=tuple(
                {
                    "schema_id": r["schema_id"],
                    "run_id": state["run_id"],
                    "evidence_id": r["evidence_id"],
                }
                for r in records
            ),
            contexts=(StateCaseContextClaim(context=state_ref, query=self.query),),
        )
        self.raw = RawCaseSopService(
            evidence=self.raw_env.evidence, sources=self.source_reader, contexts=self.raw_env.contexts
        )
        self.state = StateCaseSopService(sources=self.source_reader, contexts=self.state_env.service)

    def evaluate(self, representation: str) -> RawCaseSopEvaluation | StateCaseSopEvaluation:
        if representation == "raw":
            return self.raw.evaluate("evaluation", self.raw_selection)
        return self.state.evaluate("evaluation", self.state_selection)
