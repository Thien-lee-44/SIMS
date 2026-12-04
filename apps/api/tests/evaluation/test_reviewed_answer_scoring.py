"""Check how saved model answers are scored against reviewed case answers."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import test_review_and_scoring_with_sources as reviewed_answers
from test_shared_output_acceptance import raw_setup

from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    POLICY_HANDOFF,
)
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.evaluation import case_answers
from incident_platform.evaluation.case_answers import (
    SavedCaseReviewSource,
    load_reviewed_expected_results,
)
from incident_platform.evaluation.case_review import ReviewInputError
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.evaluation.score_saved_runs import (
    score_case_output,
    score_saved_attempt,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.storage.archive import ObservedNativeAttempt
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import RUN_COMPLETED, RUN_FAILED
from incident_platform.output.model import OutputKind
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.output.reference_output_context import parse_common_output
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.variants import instance_id

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def selection():
    return load_reviewed_expected_results(
        ROOT, review_source=reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2)),
        review_ids=("test-review-1", "test-review-2"),
        content_author_ids=frozenset({"case-answer-author"}),
    )


def sample_output(kind):
    _environment, document, *_ = raw_setup()
    document["recommended_decision"] = "human_handoff"
    document["outcome"].update(status="human_handoff", reason="Synthetic unresolved decision.",
                                operator_decision_requested="Which response is authorized?")
    document["proposed_actions"] = []
    if kind == OutputKind.WITH_SOURCE_FINDINGS:
        document["schema_id"] = kind
        document.pop("raw_source_findings")
        document["source_findings"] = []
        for claim in document["assessment"]["claims"]:
            claim["sop_refs"] = []
        return parse_observed_output(document)
    return parse_common_output(document)


def arguments(output):
    return dict(case_id="smoke-in-corridor-complete-evidence", scenario_input_id=REPORTS_WITH_COPIES,
                run_id=output.run_id, incident_id=output.incident_id,
                execution_status=RUN_COMPLETED, retry_of_run_id=None, expected_basis=output.basis,
                candidate=output, accepted_output=output, acceptance_outcome="human_handoff")


def test_checks_review_records_and_exact_sources(selection):
    assert len(selection.cases) == 30 and selection.full_reviewed_case_count == 48
    assert len(selection.review_references) == 2
    assert {case.original.annotation_status for case in selection.cases.values()} == {"draft"}
    assert all(case.answer_sha256 and case.scenario_sha256 and case.sop_sha256 for case in selection.cases.values())
    assert all(len(case.selected_step_ids) == 8 for case in selection.cases.values())
    expected = {
        ("air-handler-fan-fault-conflicting-evidence", REPORTS_WITH_COPIES): "request_information",
        ("air-handler-fan-fault-missing-evidence", REPORTS_WITH_COPIES): "recommend_action",
        ("weak-cooling-complete-evidence", REPORTS_WITH_COPIES): "request_information",
        ("smoke-in-corridor-complete-evidence", REPORTS_WITH_COPIES): "human_handoff",
        ("smoke-in-room-conflicting-evidence", REPORTS_WITH_COPIES): "human_handoff",
    }
    for key, decision in expected.items():
        assert selection.cases[key].original.expected_decision == decision
    assert not selection.cases[("smoke-in-room-conflicting-evidence", REPORTS_WITH_COPIES)].original.expects_missing_information
    corridor = selection.cases[("smoke-in-corridor-complete-evidence", REPORTS_WITH_COPIES)]
    answer_file = ROOT / "evaluation/expected_answers/smoke_in_corridor/all_reports.json"
    assert corridor.original.scenario_instance_id == instance_id(
        corridor.original.scenario_id, corridor.original.evidence_variant,
    )
    assert corridor.answer_sha256 == sha256(answer_file.read_bytes()).hexdigest()


def test_loader_cannot_replace_independent_review_quorum_with_one_receipt():
    with pytest.raises(ReviewInputError, match="distinct reviews"):
        load_reviewed_expected_results(ROOT, review_source=reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2)),
            review_ids=("test-review-1",),
            content_author_ids=frozenset({"case-answer-author"}))


def test_installed_review_source_rejects_changed_original_bytes(tmp_path, monkeypatch):
    source = reviewed_answers.Source(reviewed_answers.review(1))
    identity = "test-review-1"
    raw = source.records[identity]
    filename = "test_review.json"
    monkeypatch.setattr(case_answers, "SAVED_CASE_REVIEWS", ((identity, filename, sha256(raw).hexdigest()),))
    path = tmp_path / "evaluation/reviews/source_checked_answers" / filename
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    assert SavedCaseReviewSource(tmp_path).read_review(identity) == raw
    path.write_bytes(raw + b"\n")
    with pytest.raises(ReviewInputError, match="saved review file has changed"):
        SavedCaseReviewSource(tmp_path).read_review(identity)


@pytest.mark.parametrize("kind", ["output_with_context", "output_with_source_findings"])
def test_exact_native_output_readers_produce_actual_two_lane_agreement(selection, kind):
    output = sample_output(kind)
    result = score_case_output(selection, **arguments(output))
    assert result.candidate.output_kind == kind
    assert result.candidate.decision_type_agreement == 1.0
    assert result.accepted.decision_type_agreement == 1.0
    assert result.authored_annotation_status == "draft"
    assert all(item.value is None and item.reason for item in result.unavailable_metrics)
    other = arguments(output)
    other.update(case_id="smoke-in-room-copied-evidence", scenario_input_id=REPORTS_WITH_COPIES)
    assert score_case_output(selection, **other).candidate.decision_type_agreement == 0.0


def test_fallback_policy_failure_and_missing_do_not_manufacture_accepted_content(selection):
    output = sample_output(OutputKind.WITH_CONTEXT)
    values = arguments(output)
    values.update(accepted_output=None, execution_status="policy_handoff")
    result = score_case_output(selection, **values)
    assert result.candidate.decision_type_agreement == 1.0
    assert result.accepted.decision_type_agreement is None
    assert result.accepted.unavailable_reason
    values = arguments(output)
    values.update(execution_status=RUN_FAILED, retry_of_run_id="original-failed-attempt")
    result = score_case_output(selection, **values)
    assert result.retry_of_run_id == "original-failed-attempt"
    assert result.candidate.decision_type_agreement == 1.0
    assert result.accepted.decision_type_agreement is None
    assert result.accepted.observed_decision == HUMAN_HANDOFF
    for status in ("missing_or_unexecuted", "result_unconfirmed", "timeout", "cancelled"):
        values.update(run_id=None, incident_id=None, expected_basis=None, candidate=None,
                      accepted_output=None, execution_status=status, acceptance_outcome=None)
        missing = score_case_output(selection, **values)
        assert missing.execution_status == status
        assert missing.candidate.decision_type_agreement is None
        assert missing.accepted.decision_type_agreement is None
        assert missing.candidate.unavailable_reason and missing.accepted.unavailable_reason


def test_unavailable_original_basis_keeps_observation_without_score(selection):
    output = sample_output(OutputKind.WITH_CONTEXT)
    values = arguments(output)
    values["expected_basis"] = None
    result = score_case_output(selection, **values)
    assert result.candidate.observed_decision == HUMAN_HANDOFF
    assert result.candidate.decision_type_agreement is None
    assert result.candidate.unavailable_reason == "independent_original_basis_unavailable"


def test_cross_run_and_inconsistent_acceptance_are_rejected(selection):
    output = sample_output(OutputKind.WITH_CONTEXT)
    values = arguments(output)
    values["run_id"] = "different-run"
    with pytest.raises(ScoringInputError):
        score_case_output(selection, **values)
    values = arguments(output)
    values["acceptance_outcome"] = ACCEPTED_RECOMMENDATION
    with pytest.raises(ScoringInputError):
        score_case_output(selection, **values)


def test_action_source_membership_is_not_action_semantic_correctness(selection):
    _environment, document, *_ = raw_setup()
    output = parse_common_output(document)
    values = arguments(output)
    values.update(case_id="smoke-in-room-copied-evidence", scenario_input_id=REPORTS_WITH_COPIES,
                  acceptance_outcome=ACCEPTED_RECOMMENDATION)
    result = score_case_output(selection, **values)
    assert result.candidate.proposed_action_count == len(output.proposed_actions)
    assert result.candidate.action_sop_membership
    # The SOP in the earlier test data is not silently relabeled as the selected SOP2 source.
    assert not all(item.belongs_to_selected_source for item in result.candidate.action_sop_membership)
    assert next(item for item in result.unavailable_metrics if item.metric == "action_semantic_correctness").value is None
    trace = result.candidate.traceability
    assert trace is not None
    actions = tuple(component for component in trace.components if component.kind == "action")
    assert len(actions) == len(output.proposed_actions)
    for saved, original in zip(actions, output.proposed_actions, strict=True):
        assert saved.action_id == original.action_id
        assert saved.evidence_references == tuple(ref.model_dump(mode="json") for ref in original.evidence_refs)
        assert saved.sop_citations == tuple(ref.model_dump(mode="json") for ref in original.sop_refs)
    assert trace.independent_source_findings is None and trace.independent_source_findings_reason
    assert trace.semantic_traceability is None and trace.semantic_traceability_reason


@pytest.mark.parametrize("kind", ["output_with_context", "output_with_source_findings"])
def test_traceability_keeps_output_links_and_the_handoff_question(selection, kind):
    output = sample_output(kind)
    result = score_case_output(selection, **arguments(output),
                                trace_id="original-trace", config_id="original-config")
    assert result.original_trace_id == "original-trace"
    assert result.original_config_id == "original-config"
    trace = result.candidate.traceability
    assert trace is not None
    assert trace.normalized_output_sha256 == sha256(typed_bytes(output)).hexdigest()
    assert trace.original_basis == output.basis
    assert trace.observed_handoff
    assert trace.operator_decision_requested == output.outcome.operator_decision_requested
    assert trace.components[0].evidence_references == tuple(
        ref.model_dump(mode="json") for ref in output.assessment.claims[0].evidence_refs)
    assert trace.independent_source_findings is None
    assert result.source_profile_sha256 == selection.cases[
        (result.scenario_instance_id, result.scenario_input_id)].source_profile_sha256


def test_rejected_candidate_state_items_remain_output_declarations(selection):
    output = sample_output(OutputKind.WITH_CONTEXT)
    values = arguments(output)
    values.update(accepted_output=None, acceptance_outcome="rejected", execution_status=RUN_FAILED)
    result = score_case_output(selection, **values)
    trace = result.candidate.traceability
    assert trace is not None
    assert trace.declared_state_conflicts == tuple(
        item.model_dump(mode="json") for item in output.unresolved_conflicts)
    assert trace.declared_state_missing_items == tuple(
        item.model_dump(mode="json") for item in output.mandatory_missing_information)
    assert trace.independent_source_findings is None
    assert result.accepted.traceability is None


async def test_scoring_keeps_source_requirements_without_inventing_labels(selection):
    from test_saved_source_read_checks import raw_source_reader, read

    case_sources, _, _, _ = await raw_source_reader("off")
    await read(case_sources, SOP_CHECK_TOOL, "sop-main")
    receipts = case_sources.source_receipts
    for receipt in receipts:
        assert await case_sources.verify_receipt(receipt.receipt_id) == receipt
    # These sample fields test request scoring. Archive checks use saved run records.
    record = SimpleNamespace(
        run_id=case_sources.context.run_id, incident_id=case_sources.context.incident_id,
        trace_id=case_sources.context.trace_id, config_id="sample-settings", dt_condition=DIGITAL_TWIN_OFF,
        scenario_instance_id="smoke-in-corridor-complete-evidence", scenario_input_id=REPORTS_WITH_COPIES,
        execution_status=RUN_FAILED, retry_of_run_id=None, acceptance_basis=None, final_outcome=None,
    )
    attempt = cast(ObservedNativeAttempt, SimpleNamespace(
        record=record, acceptance=None, source_receipts=receipts))
    result = score_saved_attempt(attempt, selection)
    assert result.candidate.decision_type_agreement is None
    assert result.accepted.decision_type_agreement is None
    assert result.original_source_observations
    saved = result.original_source_observations[0]
    assert saved.original_receipt == receipts[0].model_dump(mode="json")
    assert saved.normalized_artifact_sha256 == sha256(typed_bytes(receipts[0].observation.artifact)).hexdigest()
    assert not saved.selected_for_original_acceptance
    assert saved.semantic_authority is None and saved.semantic_authority_reason
    record.dt_condition = DIGITAL_TWIN_ON
    with pytest.raises(ScoringInputError, match="condition"):
        score_saved_attempt(attempt, selection)


def test_policy_finish_cannot_reuse_historical_accepted_answer_score(selection):
    output = sample_output(OutputKind.WITH_CONTEXT)
    # These sample fields test request scoring. The B4 archive test checks run records.
    acceptance = SimpleNamespace(candidate=output,
        context=SimpleNamespace(basis=output.basis, source_receipt_ids=()),
        result=SimpleNamespace(output=output, outcome="human_handoff"))
    record = SimpleNamespace(
        run_id=output.run_id, incident_id=output.incident_id,
        trace_id="historical-trace", config_id="historical-config", dt_condition=DIGITAL_TWIN_OFF,
        scenario_instance_id="smoke-in-corridor-complete-evidence", scenario_input_id=REPORTS_WITH_COPIES,
        execution_status=RUN_COMPLETED, retry_of_run_id=None, acceptance_basis=output.basis,
        final_outcome=POLICY_HANDOFF,
    )
    attempt = cast(ObservedNativeAttempt, SimpleNamespace(
        record=record, acceptance=acceptance, source_receipts=()))
    result = score_saved_attempt(attempt, selection)
    assert result.original_final_outcome == "policy_handoff"
    assert result.acceptance_outcome == HUMAN_HANDOFF
    assert result.candidate.decision_type_agreement == 1.0
    assert result.accepted.observed_decision == HUMAN_HANDOFF
    assert result.accepted.decision_type_agreement is None
    assert result.accepted.unavailable_reason == "saved_acceptance_differs_from_policy_handoff"
