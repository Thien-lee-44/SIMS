"""Score saved runs with the reviewed rules and expected answers."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
    POLICY_HANDOFF,
)
from incident_platform.contracts.reply_check_codes import OUTPUT_BASIS_MISMATCH
from incident_platform.evaluation.campaign_coverage import UnavailableMetric
from incident_platform.evaluation.case_answers import (
    ReviewedExpectedResult,
    ReviewedExpectedResults,
)
from incident_platform.evaluation.metrics import ANSWER_ATTEMPT_MISMATCH, ScoringInputError
from incident_platform.evaluation.score_case_answers import CASE_ANSWER_METRIC_RULE
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.output.model import RecommendedDecision, ReplyStatus
from incident_platform.output.output_with_source_findings import (
    ObservedStructuredOutput,
    parse_observed_output,
)
from incident_platform.output.reference_output import CommonBasis, CommonStructuredOutput
from incident_platform.output.reference_output_context import parse_common_output

if TYPE_CHECKING:
    from incident_platform.experiments.storage.archive import ObservedNativeAttempt

ADAPTER_POLICY = "decision-type-comparison"
NativeOutput = CommonStructuredOutput | ObservedStructuredOutput


@dataclass(frozen=True)
class ActionSopMembership:
    action_id: str
    sop_id: str
    step_set: str
    step_id: str
    belongs_to_selected_source: bool
    original_evaluation_reference: dict[str, JsonValue]


@dataclass(frozen=True)
class ComponentTraceability:
    kind: Literal["claim", "action"]
    claim_id: str
    action_id: str | None
    evidence_references: tuple[dict[str, JsonValue], ...]
    sop_citations: tuple[dict[str, JsonValue], ...]
    digital_twin_citations: tuple[dict[str, JsonValue], ...]


@dataclass(frozen=True)
class OutputTraceability:
    normalized_output_sha256: str
    original_basis: CommonBasis
    components: tuple[ComponentTraceability, ...]
    declared_source_findings: tuple[dict[str, JsonValue], ...]
    declared_state_conflicts: tuple[dict[str, JsonValue], ...]
    declared_state_missing_items: tuple[dict[str, JsonValue], ...]
    observed_handoff: bool
    operator_decision_requested: str | None
    independent_source_findings: None = None
    independent_source_findings_reason: str = "output references are declarations; independently verified original source receipts required for applicability"
    semantic_traceability: None = None
    semantic_traceability_reason: str = "reference presence and resolution do not establish semantic support or full coverage"


@dataclass(frozen=True)
class DecisionLane:
    output_kind: str | None
    observed_decision: RecommendedDecision | None
    observed_run_status: ReplyStatus | None
    decision_type_agreement: float | None
    unavailable_reason: str | None
    proposed_action_count: int | None
    action_sop_membership: tuple[ActionSopMembership, ...]
    action_membership_unavailable_reason: str | None
    traceability: OutputTraceability | None = None
    traceability_unavailable_reason: str | None = None


@dataclass(frozen=True)
class OriginalSourceObservation:
    """Source findings from the saved run receipt."""

    receipt_id: str
    normalized_receipt_sha256: str
    normalized_artifact_sha256: str
    original_basis: CommonBasis
    source_profile_sha256: str
    dt_condition: str
    selected_for_original_acceptance: bool
    original_receipt: dict[str, JsonValue]
    semantic_authority: None = None
    semantic_authority_reason: str = "An independent review must check the action or handoff against its sources."


@dataclass(frozen=True)
class SavedDecisionDetails:
    scenario_instance_id: str
    scenario_input_id: str
    run_id: str | None
    retry_of_run_id: str | None
    execution_status: str
    acceptance_outcome: str | None
    expected_decision: RecommendedDecision
    expected_end_status: ReplyStatus
    answer_sha256: str
    scenario_sha256: str
    sop_sha256: str
    authored_annotation_status: str
    review_references: tuple[tuple[str, str], ...]
    candidate: DecisionLane
    accepted: DecisionLane
    unavailable_metrics: tuple[UnavailableMetric, ...]
    original_trace_id: str | None = None
    original_config_id: str | None = None
    source_profile_sha256: str | None = None
    original_source_observations: tuple[OriginalSourceObservation, ...] = ()
    source_observations_unavailable_reason: str | None = "no independently inspected source receipts supplied"
    original_final_outcome: str | None = None
    metric_basis: str = CASE_ANSWER_METRIC_RULE
    adapter_policy: str = ADAPTER_POLICY
    scope: str = "Decision type agreement with the reviewed answers"


def _exact_output(value: NativeOutput) -> NativeOutput:
    if isinstance(value, ObservedStructuredOutput):
        return parse_observed_output(value)
    return parse_common_output(value)


def _lane(
    output: NativeOutput | None, expected_answer: ReviewedExpectedResult, *, unavailable_reason: str | None,
) -> DecisionLane:
    if output is None:
        return DecisionLane(None, None, None, None, unavailable_reason or "no_saved_output",
                            None, (), "no_saved_output",
                            traceability_unavailable_reason="no_saved_output")
    memberships = tuple(ActionSopMembership(
        action_id=action.action_id, sop_id=citation.step_ref.sop_id,
        step_set=citation.step_ref.step_set, step_id=citation.step_ref.step_id,
        belongs_to_selected_source=(
            citation.step_ref.sop_id == expected_answer.sop_id
            and citation.step_ref.step_set == expected_answer.step_set
            and citation.step_ref.step_id in expected_answer.selected_step_ids
        ),
        original_evaluation_reference=citation.evaluation.model_dump(mode="json"),
    ) for action in output.proposed_actions for citation in action.sop_refs)
    components = tuple(ComponentTraceability(
        kind="claim", claim_id=claim.claim_id, action_id=None,
        evidence_references=tuple(ref.model_dump(mode="json") for ref in claim.evidence_refs),
        sop_citations=tuple(ref.model_dump(mode="json") for ref in claim.sop_refs),
        digital_twin_citations=tuple(ref.model_dump(mode="json") for ref in claim.digital_twin_refs),
    ) for claim in output.assessment.claims) + tuple(ComponentTraceability(
        kind="action", claim_id=action.claim_id, action_id=action.action_id,
        evidence_references=tuple(ref.model_dump(mode="json") for ref in action.evidence_refs),
        sop_citations=tuple(ref.model_dump(mode="json") for ref in action.sop_refs),
        digital_twin_citations=tuple(ref.model_dump(mode="json") for ref in action.digital_twin_refs),
    ) for action in output.proposed_actions)
    findings = output.source_findings if isinstance(output, ObservedStructuredOutput) else output.raw_source_findings
    traceability = OutputTraceability(
        normalized_output_sha256=hash_bytes(typed_bytes(output)),
        original_basis=output.basis, components=components,
        declared_source_findings=tuple(finding.model_dump(mode="json") for finding in findings),
        declared_state_conflicts=tuple(item.model_dump(mode="json") for item in output.unresolved_conflicts),
        declared_state_missing_items=tuple(item.model_dump(mode="json") for item in output.mandatory_missing_information),
        observed_handoff=output.recommended_decision == HUMAN_HANDOFF,
        operator_decision_requested=output.outcome.operator_decision_requested,
    )
    return DecisionLane(
        output_kind=output.schema_id,
        observed_decision=output.recommended_decision,
        observed_run_status=output.outcome.status,
        decision_type_agreement=(
            float(output.recommended_decision == expected_answer.original.expected_decision)
            if unavailable_reason is None else None
        ),
        unavailable_reason=unavailable_reason,
        proposed_action_count=len(output.proposed_actions), action_sop_membership=memberships,
        action_membership_unavailable_reason=None if memberships else "no_action_sop_citations",
        traceability=traceability,
    )


def score_case_output(
    selection: ReviewedExpectedResults, *, case_id: str, scenario_input_id: str,
    run_id: str | None, incident_id: str | None, execution_status: str,
    retry_of_run_id: str | None, expected_basis: CommonBasis | None,
    candidate: NativeOutput | None, accepted_output: NativeOutput | None,
    acceptance_outcome: str | None,
    trace_id: str | None = None, config_id: str | None = None,
) -> SavedDecisionDetails:
    """Keep the recorded outputs and all cases with failed, unconfirmed or missing results.

Candidate agreement includes saved rejected candidates, explicitly separate
from accepted content. Accepted agreement requires completed original execution
and actual saved accepted output. Policy/fallback outcomes never supply text.
"""
    key = case_id, scenario_input_id
    if key not in selection.cases:
        raise ScoringInputError(ANSWER_ATTEMPT_MISMATCH, "This run is outside the case set with reviewed answers.")
    expected_answer = selection.cases[key]
    candidate = _exact_output(candidate) if candidate is not None else None
    accepted_output = _exact_output(accepted_output) if accepted_output is not None else None
    for output in (candidate, accepted_output):
        if output is not None and (
            run_id is None or incident_id is None
            or (output.run_id, output.incident_id) != (run_id, incident_id)
            or (expected_basis is not None and output.basis != expected_basis)
        ):
            raise ScoringInputError(OUTPUT_BASIS_MISMATCH, "The saved output names a different run, incident or input.")
    if accepted_output is not None and (
        candidate is None or accepted_output != candidate
        or acceptance_outcome != {
            "recommend_action": ACCEPTED_RECOMMENDATION,
            "request_information": INFORMATION_REQUIRED,
            HUMAN_HANDOFF: HUMAN_HANDOFF,
        }[accepted_output.recommended_decision]
    ):
        raise ScoringInputError("ACCEPTED_OUTPUT_MISMATCH", "accepted content must be the original candidate with an accepted outcome")
    candidate_reason = None if candidate is not None else "candidate_not_saved"
    accepted_reason = (
        "accepted_output_not_saved"
        if accepted_output is None else None
    )
    if accepted_output is not None and execution_status not in {RUN_COMPLETED, "finished_after_review"}:
        accepted_reason = "original_attempt_not_completed"
    if expected_basis is None:
        if candidate is not None:
            candidate_reason = "independent_original_basis_unavailable"
        if accepted_output is not None:
            accepted_reason = "independent_original_basis_unavailable"
    return SavedDecisionDetails(
        scenario_instance_id=case_id, scenario_input_id=scenario_input_id, run_id=run_id,
        retry_of_run_id=retry_of_run_id, execution_status=execution_status,
        acceptance_outcome=acceptance_outcome,
        expected_decision=expected_answer.original.expected_decision,
        expected_end_status=expected_answer.original.expected_end_status,
        answer_sha256=expected_answer.answer_sha256, scenario_sha256=expected_answer.scenario_sha256,
        sop_sha256=expected_answer.sop_sha256, authored_annotation_status=expected_answer.original.annotation_status,
        review_references=selection.review_references,
        candidate=_lane(candidate, expected_answer, unavailable_reason=candidate_reason),
        accepted=_lane(accepted_output, expected_answer, unavailable_reason=accepted_reason),
        unavailable_metrics=(
            UnavailableMetric("native_task_correctness", "Decision agreement covers the decision type only"),
            UnavailableMetric("action_semantic_correctness", "This check shows which SOP steps the proposed actions cite."),
            UnavailableMetric("sop_applicability_and_authority", "selected source membership does not establish applicable/authorized action"),
            UnavailableMetric("handoff_authority", "matching the handoff class does not establish human authority or an accepted command"),
            UnavailableMetric("typed_missing_conflict_recall", "Scoring needs checked answers and links from each missing or conflicting item to its source."),
            UnavailableMetric("semantic_grounding", "Evidence support needs a separate check."),
        ),
        original_trace_id=trace_id, original_config_id=config_id,
        source_profile_sha256=expected_answer.source_profile_sha256,
    )


def score_saved_attempt(
    attempt: "ObservedNativeAttempt", selection: ReviewedExpectedResults,
) -> SavedDecisionDetails:
    """Read one attempt after the archive reader checks its saved proofs.

    This function does not replace that reader or its separately installed run
    proof verifier. Original receipt content is saved separately from model
    declarations; no receipt load alone grants applicability or semantic authority.
    """
    record, acceptance = attempt.record, attempt.acceptance
    if acceptance is not None and record.acceptance_basis != acceptance.context.basis:
        raise ScoringInputError(OUTPUT_BASIS_MISMATCH, "observed acceptance differs from saved entry basis")
    result = score_case_output(
        selection, case_id=record.scenario_instance_id, scenario_input_id=record.scenario_input_id,
        run_id=record.run_id, incident_id=record.incident_id,
        execution_status=record.execution_status, retry_of_run_id=record.retry_of_run_id,
        expected_basis=acceptance.context.basis if acceptance else None,
        candidate=acceptance.candidate if acceptance else None,
        accepted_output=acceptance.result.output if acceptance else None,
        acceptance_outcome=acceptance.result.outcome if acceptance else None,
        trace_id=record.trace_id, config_id=record.config_id,
    )
    selected_ids = set(acceptance.context.source_receipt_ids) if acceptance else set()
    receipt_ids = {receipt.receipt_id for receipt in attempt.source_receipts}
    if len(receipt_ids) != len(attempt.source_receipts) or not selected_ids <= receipt_ids:
        raise ScoringInputError(OUTPUT_BASIS_MISMATCH, "original acceptance receipt inventory is missing or repeated")
    original_sources = []
    for receipt in attempt.source_receipts:
        if ((receipt.context.run_id, receipt.context.incident_id, receipt.case_id,
             receipt.source_profile_sha256, receipt.dt_mode) !=
            (record.run_id, record.incident_id, record.scenario_instance_id,
             result.source_profile_sha256, record.dt_condition)):
            raise ScoringInputError(ANSWER_ATTEMPT_MISMATCH, "original source receipt differs from run/case/profile/condition")
        selected = receipt.receipt_id in selected_ids
        if selected and acceptance is not None and receipt.basis != acceptance.context.basis:
            raise ScoringInputError(OUTPUT_BASIS_MISMATCH, "selected original receipt differs from acceptance basis")
        original_sources.append(OriginalSourceObservation(
            receipt_id=receipt.receipt_id,
            normalized_receipt_sha256=hash_bytes(typed_bytes(receipt)),
            normalized_artifact_sha256=hash_bytes(typed_bytes(receipt.observation.artifact)),
            original_basis=receipt.basis, source_profile_sha256=receipt.source_profile_sha256,
            dt_condition=receipt.dt_mode, selected_for_original_acceptance=selected,
            original_receipt=receipt.model_dump(mode="json"),
        ))
    # B4 may save an assessed answer before ending with a policy handoff.
    # Keep that original content visible, but it is not the policy final's
    # accepted answer and must not earn a score for the run’s final decision.
    accepted_lane = result.accepted
    if record.final_outcome == POLICY_HANDOFF:
        accepted_lane = replace(accepted_lane, decision_type_agreement=None,
                                unavailable_reason="saved_acceptance_differs_from_policy_handoff")
    return replace(result, accepted=accepted_lane, original_final_outcome=record.final_outcome,
                   original_source_observations=tuple(original_sources),
                   source_observations_unavailable_reason=(None if original_sources
                       else "source_checks_not_saved"))
