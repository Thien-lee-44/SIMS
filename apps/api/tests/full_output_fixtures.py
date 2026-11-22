"""Non-operational output2 fixtures using actual SOP/DT recomputation ports."""

from copy import deepcopy
from dataclasses import dataclass

from sop_engine_fixtures import History, Sources, definition, evidence, prior_ref, setup
from sop_fixtures import Doc

from incident_platform.contracts.artifact_references import EvaluationRef
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.output import (
    FullOutputContext,
    FullOutputValidationResult,
    validate_full_output,
)
from incident_platform.sop import evaluate_sop
from incident_platform.state.binding import bind_incident_state


@dataclass
class Fixture:
    output: Doc
    context: FullOutputContext
    state: Doc | None
    sources: Sources
    dt_service: ContextService | None = None

    def validate(self) -> FullOutputValidationResult:
        return validate_full_output(
            self.output,
            self.context,
            retained_state=self.state,
            source_reader=self.sources,
            context_service=self.dt_service,
        )

    def context_update(self, **values: object) -> None:
        document = self.context.model_dump(mode="json")
        document.update(values)
        self.context = FullOutputContext.model_validate(document)


class CurrentEvaluations:
    """Explicit test-owned candidates; not the accepted canonical-history index."""

    def __init__(self, value: Fixture) -> None:
        self.documents = dict(value.sources.history.evaluations)

    def load(self, reference: EvaluationRef) -> bytes | None:
        return self.documents.get(reference.evaluation_id)


def fixture(
    *, records: list[Doc] | None = None, sop: Doc | None = None, state: Doc | None = None
) -> Fixture:
    sources, retained, inp = setup(records, sop=sop, state=state)
    evaluation = evaluate_sop(
        "synthetic-current-evaluation", inp, retained_state=retained, source_reader=sources
    )
    sources.history = History((evaluation,))
    sop_citation = {
        "evaluation": prior_ref(evaluation),
        "step_ref": evaluation.step_results[0].step_ref.model_dump(),
    }
    refs = [r.model_dump(mode="json") for r in inp.evidence_sources]
    basis = {"kind": "state", "state": inp.state.model_dump(mode="json")}
    output = {
        "schema_id": "structured_output",
        "schema_version": "2.0.0",
        "run_id": retained["run_id"],
        "incident_id": retained["incident_id"],
        "basis": basis,
        "assessment": {
            "summary": "NON-OPERATIONAL synthetic evaluation.",
            "claims": [
                {
                    "claim_id": "claim-assessment",
                    "statement": "The synthetic flag is true.",
                    "evidence_refs": refs,
                    "sop_refs": [],
                    "digital_twin_refs": [],
                }
            ],
        },
        "recommended_decision": "recommend_action",
        "proposed_actions": [
            {
                "action_id": "synthetic-action",
                "claim_id": "claim-action",
                "description": "Synthetic template A.",
                "evidence_refs": refs,
                "sop_refs": [sop_citation],
                "digital_twin_refs": [],
            }
        ],
        "unresolved_conflicts": [],
        "mandatory_missing_information": [],
        "terminal": {
            "status": "final_recommendation",
            "reason": "Synthetic test only.",
            "operator_decision_requested": None,
        },
    }
    context = FullOutputContext.model_validate(
        {
            "run_id": retained["run_id"],
            "incident_id": retained["incident_id"],
            "basis": basis,
            "evidence_sources": refs,
            "sop_evaluations": [prior_ref(evaluation)],
            "dt_contexts": [],
            "counts": {
                "retrieval_count": retained["routing_metadata"]["retrieval_count"],
                "replan_count": retained["routing_metadata"]["replan_count"],
                "agent_call_count": 0,
            },
            "policy": {
                "policy_id": "synthetic-output-policy",
                "policy_version": "r1",
                "max_retrievals": 3,
                "max_replans": 3,
                "max_agent_calls": 3,
                "max_raw_output_chars": 100000,
            },
            "handoff_decision_requested": "Review the non-operational synthetic result.",
        }
    )
    result = Fixture(output, context, retained, sources)
    if evaluation.missing_item_proposals:
        information(result)
        output["mandatory_missing_information"] = [
            {
                "missing_information_id": p.missing_information_id,
                "question": p.question,
                "required_by": p.required_by,
                "evidence_refs": [],
            }
            for p in evaluation.missing_item_proposals
        ]
    return result


def handoff(value: Fixture) -> None:
    value.output.update(recommended_decision="human_handoff", proposed_actions=[])
    value.output["terminal"] = {
        "status": "human_handoff",
        "reason": "Synthetic review required.",
        "operator_decision_requested": "Review the synthetic conclusion.",
    }


def information(value: Fixture) -> None:
    value.output.update(recommended_decision="request_information", proposed_actions=[])
    value.output["terminal"] = {
        "status": "information_required",
        "reason": "Synthetic mandatory fact is unavailable.",
        "operator_decision_requested": None,
    }


def raw(value: Fixture) -> None:
    handoff(value)
    basis = {
        "kind": "raw_evidence",
        "run_id": value.context.run_id,
        "incident_id": value.context.incident_id,
        "evidence_sources": [r.model_dump(mode="json") for r in value.context.evidence_sources],
    }
    value.output["basis"] = basis
    value.context_update(basis=basis, sop_evaluations=[], dt_contexts=[])
    value.state = None


def state_update(value: Fixture, **changes: object) -> None:
    assert value.state is not None
    value.state.update(changes)
    if value.state["state_version"] == 0:
        value.state["state_version"] = 1
    basis = {"kind": "state", "state": bind_incident_state(value.state).model_dump(mode="json")}
    value.output["basis"] = basis
    value.context_update(basis=basis, sop_evaluations=[])


def optional_unknown() -> Fixture:
    sop = definition(mandatory=False)
    sop["steps"][0]["applicability"] = {"op": "literal", "value": True}
    return fixture(records=[evidence({})], sop=sop)


def with_dt(*, as_of: str = "2026-10-24T03:00:00Z", complete: bool = True) -> Fixture:
    from test_digital_twin_context import _environment

    value = fixture()
    env = _environment(state=bind_incident_state(value.state), as_of=as_of, complete=complete)
    env.sources.state = value.state
    context = env.service.retrieve(env.query)
    reference = env.sources.retain(context)
    value.context_update(dt_contexts=[reference.model_dump(mode="json")])
    value.dt_service = env.service
    value.output["assessment"]["claims"][0]["digital_twin_refs"] = [
        {
            "context": reference.model_dump(mode="json"),
            "entity_ids": [e.entity_id for e in context.entities],
            "relation_ids": [r.relation_id for r in context.relations],
        }
    ]
    return value


def clone_claim(value: Fixture) -> Doc:
    claim = deepcopy(value.output["assessment"]["claims"][0])
    claim.update(
        claim_id="second-claim",
        statement="A second synthetic statement requires independent judgment.",
    )
    value.output["assessment"]["claims"].append(claim)
    return claim
