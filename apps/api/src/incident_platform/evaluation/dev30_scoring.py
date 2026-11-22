"""Operational output3/output4 pilot-class diagnostics, not native task correctness.

The user-selected diagnostic reuses Gold3's exact decision equality arithmetic.
It does not reinterpret source applicability, policy handoff or a failed attempt
as a correct action. Callers supply independently inspected original observations;
this pure projection grants no archive, source or acceptance authority.
"""

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from pydantic import JsonValue

from incident_platform.evaluation.campaign_coverage import B4AttemptCoverage, UnavailableMetric
from incident_platform.evaluation.dev30_gold import Dev30GoldCase, Dev30GoldSelection
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.evaluation.pilot_scoring import PILOT_METRIC_VERSION_V3
from incident_platform.experiments.b4_native_records import B4NativeConfigV7
from incident_platform.experiments.benchmark_artifacts import BenchmarkAttempt
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.output.common_context import parse_common_output
from incident_platform.output.common_model import CommonBasis, CommonStructuredOutput
from incident_platform.output.model import RecommendedDecision, TerminalStatus
from incident_platform.output.observed_model import ObservedStructuredOutput, parse_observed_output
from incident_platform.persistence.five_role_records import CommonAcceptanceStarted

if TYPE_CHECKING:
    from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt

ADAPTER_POLICY = "native-output-pilot-class-diagnostic-r1"
NativeOutput = CommonStructuredOutput | ObservedStructuredOutput


@dataclass(frozen=True)
class ActionSopMembership:
    action_id: str
    sop_id: str
    sop_data_version: str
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
    output_schema_version: str | None
    observed_decision: RecommendedDecision | None
    observed_terminal_status: TerminalStatus | None
    pilot_decision_class_agreement: float | None
    unavailable_reason: str | None
    proposed_action_count: int | None
    action_sop_membership: tuple[ActionSopMembership, ...]
    action_membership_unavailable_reason: str | None
    traceability: OutputTraceability | None = None
    traceability_unavailable_reason: str | None = None


@dataclass(frozen=True)
class OriginalSourceObservation:
    """Original inspected receipt content; source findings are not gold labels."""

    receipt_id: str
    normalized_receipt_sha256: str
    normalized_artifact_sha256: str
    original_basis: CommonBasis
    source_profile_sha256: str
    dt_condition: str
    selected_for_original_acceptance: bool
    original_receipt: dict[str, JsonValue]
    semantic_authority: None = None
    semantic_authority_reason: str = "original source observation does not itself establish a reviewed action or handoff oracle"


@dataclass(frozen=True)
class NativeDecisionDiagnostic:
    scenario_instance_id: str
    scenario_version: str
    run_id: str | None
    retry_of_run_id: str | None
    execution_status: str
    acceptance_outcome: str | None
    expected_pilot_decision: RecommendedDecision
    expected_pilot_terminal_status: TerminalStatus
    gold_sha256: str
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
    original_terminal_outcome: str | None = None
    metric_basis: str = PILOT_METRIC_VERSION_V3
    adapter_policy: str = ADAPTER_POLICY
    scope: str = "reviewed pilot-class agreement only; not native task/SOP/action correctness"


def _exact_output(value: NativeOutput) -> NativeOutput:
    if isinstance(value, ObservedStructuredOutput):
        return parse_observed_output(value)
    return parse_common_output(value)


def _lane(
    output: NativeOutput | None, gold: Dev30GoldCase, *, unavailable_reason: str | None,
) -> DecisionLane:
    if output is None:
        return DecisionLane(None, None, None, None, unavailable_reason or "no_retained_output",
                            None, (), "no_retained_output",
                            traceability_unavailable_reason="no_retained_output")
    memberships = tuple(ActionSopMembership(
        action_id=action.action_id, sop_id=citation.step_ref.sop_id,
        sop_data_version=citation.step_ref.sop_data_version, step_id=citation.step_ref.step_id,
        belongs_to_selected_source=(
            citation.step_ref.sop_id == gold.sop_id
            and citation.step_ref.sop_data_version == gold.sop_data_version
            and citation.step_ref.step_id in gold.selected_step_ids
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
        normalized_output_sha256=sha256(typed_bytes(output)).hexdigest(),
        original_basis=output.basis, components=components,
        declared_source_findings=tuple(finding.model_dump(mode="json") for finding in findings),
        declared_state_conflicts=tuple(item.model_dump(mode="json") for item in output.unresolved_conflicts),
        declared_state_missing_items=tuple(item.model_dump(mode="json") for item in output.mandatory_missing_information),
        observed_handoff=output.recommended_decision == "human_handoff",
        operator_decision_requested=output.terminal.operator_decision_requested,
    )
    return DecisionLane(
        output_schema_version=output.schema_version,
        observed_decision=output.recommended_decision,
        observed_terminal_status=output.terminal.status,
        pilot_decision_class_agreement=(
            float(output.recommended_decision == gold.original.expected_decision)
            if unavailable_reason is None else None
        ),
        unavailable_reason=unavailable_reason,
        proposed_action_count=len(output.proposed_actions), action_sop_membership=memberships,
        action_membership_unavailable_reason=None if memberships else "no_action_sop_citations",
        traceability=traceability,
    )


def score_dev30_output(
    selection: Dev30GoldSelection, *, case_id: str, scenario_version: str,
    run_id: str | None, incident_id: str | None, execution_status: str,
    retry_of_run_id: str | None, expected_basis: CommonBasis | None,
    candidate: NativeOutput | None, accepted_output: NativeOutput | None,
    acceptance_outcome: str | None,
    trace_id: str | None = None, config_id: str | None = None,
) -> NativeDecisionDiagnostic:
    """Keep both original output lanes and every failed/pending/missing sample.

Candidate agreement includes retained rejected candidates, explicitly separate
from accepted content. Accepted agreement requires completed original execution
and actual retained accepted output. Policy/fallback outcomes never supply text.
"""
    key = case_id, scenario_version
    if key not in selection.cases:
        raise ScoringInputError("GOLD_ATTEMPT_MISMATCH", "attempt is outside reviewed DEV30 selection")
    gold = selection.cases[key]
    candidate = _exact_output(candidate) if candidate is not None else None
    accepted_output = _exact_output(accepted_output) if accepted_output is not None else None
    for output in (candidate, accepted_output):
        if output is not None and (
            run_id is None or incident_id is None
            or (output.run_id, output.incident_id) != (run_id, incident_id)
            or (expected_basis is not None and output.basis != expected_basis)
        ):
            raise ScoringInputError("OUTPUT_BASIS_MISMATCH", "retained output differs from original run/incident/basis")
    if accepted_output is not None and (
        candidate is None or accepted_output != candidate
        or acceptance_outcome != {
            "recommend_action": "accepted_recommendation",
            "request_information": "information_required",
            "human_handoff": "human_handoff",
        }[accepted_output.recommended_decision]
    ):
        raise ScoringInputError("ACCEPTED_OUTPUT_MISMATCH", "accepted content must be the original candidate with an accepted outcome")
    candidate_reason = None if candidate is not None else "no_retained_native_candidate"
    accepted_reason = (
        "no_retained_accepted_output_policy_or_fallback_is_not_content"
        if accepted_output is None else None
    )
    if accepted_output is not None and execution_status not in {"completed", "assessed_terminal"}:
        accepted_reason = "original_attempt_not_completed"
    if expected_basis is None:
        if candidate is not None:
            candidate_reason = "independent_original_basis_unavailable"
        if accepted_output is not None:
            accepted_reason = "independent_original_basis_unavailable"
    return NativeDecisionDiagnostic(
        scenario_instance_id=case_id, scenario_version=scenario_version, run_id=run_id,
        retry_of_run_id=retry_of_run_id, execution_status=execution_status,
        acceptance_outcome=acceptance_outcome,
        expected_pilot_decision=gold.original.expected_decision,
        expected_pilot_terminal_status=gold.original.expected_terminal_status,
        gold_sha256=gold.gold_sha256, scenario_sha256=gold.scenario_sha256,
        sop_sha256=gold.sop_sha256, authored_annotation_status=gold.original.annotation_status,
        review_references=selection.review_references,
        candidate=_lane(candidate, gold, unavailable_reason=candidate_reason),
        accepted=_lane(accepted_output, gold, unavailable_reason=accepted_reason),
        unavailable_metrics=(
            UnavailableMetric("native_task_correctness", "pilot decision class is not native full-task/SOP correctness"),
            UnavailableMetric("action_semantic_correctness", "free-text actions have no reviewed template-ID oracle; SOP membership is structural only"),
            UnavailableMetric("sop_applicability_and_authority", "selected source membership does not establish applicable/authorized action"),
            UnavailableMetric("handoff_authority", "matching the handoff class does not establish human authority or an accepted command"),
            UnavailableMetric("typed_missing_conflict_recall", "no reviewed native item oracle and State-to-source item mapping"),
            UnavailableMetric("semantic_grounding", "pilot decision equality does not assess semantic evidence support"),
        ),
        original_trace_id=trace_id, original_config_id=config_id,
        source_profile_sha256=gold.source_profile_sha256,
    )


def score_dev30_common_attempt(
    attempt: BenchmarkAttempt, selection: Dev30GoldSelection,
) -> NativeDecisionDiagnostic:
    """Convenience adapter for a config6 attempt returned by independent archive inspection."""
    record, execution = attempt.record, attempt.execution
    acceptance = execution.acceptance
    basis = acceptance.context.basis if acceptance else None
    if basis is None and execution.payload_adaptation is not None:
        basis = execution.payload_adaptation.scope.context.basis
    if basis is None:
        entries = [event.observation for event in execution.role_events
                   if isinstance(event.observation, CommonAcceptanceStarted)]
        if entries:
            basis = entries[-1].context.basis
    return score_dev30_output(
        selection, case_id=record.scenario_instance_id,
        scenario_version=record.scenario_version,
        run_id=record.run_id, incident_id=record.incident_id, execution_status=record.execution_status,
        retry_of_run_id=record.retry_of_run_id, expected_basis=basis,
        candidate=execution.candidate,
        accepted_output=acceptance.result.output if acceptance else None,
        acceptance_outcome=acceptance.result.outcome if acceptance else None,
        trace_id=record.trace_id, config_id=record.config_id,
    )


def score_dev30_b4_attempt(
    attempt: B4AttemptCoverage, config: B4NativeConfigV7, selection: Dev30GoldSelection,
) -> NativeDecisionDiagnostic:
    """Score the exact parsed original B4 entries, preserving policy-only null content."""
    record = attempt.original
    if (record.config_id, record.config_hash) != (config.config_id, config.config_hash):
        raise ScoringInputError("GOLD_ATTEMPT_MISMATCH", "B4 attempt differs from independent configuration")
    return score_dev30_output(
        selection, case_id=config.reference_b3.scenario.scenario_instance_id,
        scenario_version=config.reference_b3.scenario.scenario_version,
        run_id=record.run_id, incident_id=record.incident_id,
        execution_status=record.workflow_disposition, retry_of_run_id=record.retry_of_run_id,
        expected_basis=attempt.acceptance_basis, candidate=attempt.candidate,
        accepted_output=attempt.accepted_output, acceptance_outcome=attempt.acceptance_outcome,
        trace_id=record.trace_id, config_id=record.config_id,
    )


def score_dev30_observed_attempt(
    attempt: "ObservedNativeAttempt", selection: Dev30GoldSelection,
) -> NativeDecisionDiagnostic:
    """Project an original config8 attempt after the owned archive reader verified it.

    This function does not replace that reader or its independently installed owner
    proof verifier. Original receipt content is retained separately from model
    declarations; no receipt load alone grants applicability or semantic authority.
    """
    record, acceptance = attempt.record, attempt.acceptance
    if acceptance is not None and record.acceptance_basis != acceptance.context.basis:
        raise ScoringInputError("OUTPUT_BASIS_MISMATCH", "observed acceptance differs from retained entry basis")
    result = score_dev30_output(
        selection, case_id=record.scenario_instance_id, scenario_version=record.scenario_version,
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
        raise ScoringInputError("OUTPUT_BASIS_MISMATCH", "original acceptance receipt inventory is missing or repeated")
    original_sources = []
    for receipt in attempt.source_receipts:
        if ((receipt.context.run_id, receipt.context.incident_id, receipt.case_id,
             receipt.source_profile_sha256, receipt.dt_mode) !=
            (record.run_id, record.incident_id, record.scenario_instance_id,
             result.source_profile_sha256, record.dt_condition)):
            raise ScoringInputError("GOLD_ATTEMPT_MISMATCH", "original source receipt differs from run/case/profile/condition")
        selected = receipt.receipt_id in selected_ids
        if selected and acceptance is not None and receipt.basis != acceptance.context.basis:
            raise ScoringInputError("OUTPUT_BASIS_MISMATCH", "selected original receipt differs from acceptance basis")
        original_sources.append(OriginalSourceObservation(
            receipt_id=receipt.receipt_id,
            normalized_receipt_sha256=sha256(typed_bytes(receipt)).hexdigest(),
            normalized_artifact_sha256=sha256(typed_bytes(receipt.observation.artifact)).hexdigest(),
            original_basis=receipt.basis, source_profile_sha256=receipt.source_profile_sha256,
            dt_condition=receipt.dt_mode, selected_for_original_acceptance=selected,
            original_receipt=receipt.model_dump(mode="json"),
        ))
    # B4 may retain an earlier assessed answer before a later owned a7 stop.
    # Keep that original content visible, but it is not the policy terminal's
    # accepted answer and must not earn an accepted terminal diagnostic score.
    accepted_lane = result.accepted
    if record.terminal_outcome == "policy_handoff":
        accepted_lane = replace(accepted_lane, pilot_decision_class_agreement=None,
                                unavailable_reason="historical_acceptance_is_not_policy_handoff_terminal_content")
    return replace(result, accepted=accepted_lane, original_terminal_outcome=record.terminal_outcome,
                   original_source_observations=tuple(original_sources),
                   source_observations_unavailable_reason=(None if original_sources
                       else "no_original_source_receipts_retained_for_attempt"))
