"""Source-only test definitions for reviewed-pilot/native-output diagnostics.

Outputs below are explicit synthetic fixtures, never authored gold or model results.
"""

from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from typing import cast

import pytest
from test_common_output3 import raw_setup

from incident_platform.evaluation.dev30_gold import (
    RETAINED_GOLD3_REVIEWS,
    RetainedGold3ReviewSource,
    load_dev30_gold,
)
from incident_platform.evaluation.dev30_scoring import score_dev30_observed_attempt, score_dev30_output
from incident_platform.evaluation.development_review import ReviewInputError
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.output.common_context import parse_common_output
from incident_platform.output.observed_model import parse_observed_output
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def selection():
    return load_dev30_gold(
        ROOT, review_source=RetainedGold3ReviewSource(ROOT),
        review_ids=tuple(row[0] for row in RETAINED_GOLD3_REVIEWS),
        content_author_ids=frozenset({"automated-dev8-gold-author"}),
    )


def fixture_output(version):
    _environment, document, *_ = raw_setup()
    document["recommended_decision"] = "human_handoff"
    document["terminal"].update(status="human_handoff", reason="Synthetic unresolved decision.",
                                operator_decision_requested="Which response is authorized?")
    document["proposed_actions"] = []
    if version == "4.0.0":
        document["schema_version"] = version
        document.pop("raw_source_findings")
        document["source_findings"] = []
        for claim in document["assessment"]["claims"]:
            claim["sop_refs"] = []
        return parse_observed_output(document)
    return parse_common_output(document)


def arguments(output):
    return dict(case_id="fire-corridor-smoke-01.clean", scenario_version="r1",
                run_id=output.run_id, incident_id=output.incident_id,
                execution_status="completed", retry_of_run_id=None, expected_basis=output.basis,
                candidate=output, accepted_output=output, acceptance_outcome="human_handoff")


def test_original_gold_reviews_and_source_bindings_are_preserved(selection):
    assert len(selection.cases) == 30 and selection.full_reviewed_case_count == 48
    assert len(selection.review_references) == 2
    assert {case.original.annotation_status for case in selection.cases.values()} == {"draft"}
    assert all(case.gold_sha256 and case.scenario_sha256 and case.sop_sha256 for case in selection.cases.values())
    assert all(len(case.selected_step_ids) == 8 for case in selection.cases.values())
    expected = {
        ("equipment-ahu-fan-fault-01.conflicting", "r2"): "request_information",
        ("equipment-ahu-fan-fault-01.missing", "r2"): "recommend_action",
        ("equipment-cooling-degradation-01.clean", "r1"): "request_information",
        ("fire-corridor-smoke-01.clean", "r1"): "human_handoff",
        ("fire-smoke-room-01.conflicting", "r2"): "human_handoff",
    }
    for key, decision in expected.items():
        assert selection.cases[key].original.expected_decision == decision
    assert not selection.cases[("fire-smoke-room-01.conflicting", "r2")].original.expects_missing_information


def test_loader_cannot_replace_independent_review_quorum_with_one_receipt():
    with pytest.raises(ReviewInputError, match="distinct reviews"):
        load_dev30_gold(ROOT, review_source=RetainedGold3ReviewSource(ROOT),
            review_ids=(RETAINED_GOLD3_REVIEWS[0][0],),
            content_author_ids=frozenset({"automated-dev8-gold-author"}))


def test_installed_review_source_rejects_changed_original_bytes(tmp_path):
    identity, filename, _digest = RETAINED_GOLD3_REVIEWS[0]
    path = tmp_path / "evaluation/dev_reviews/dev-gold-r3" / filename
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / "evaluation/dev_reviews/dev-gold-r3" / filename).read_bytes() + b"\n")
    with pytest.raises(ReviewInputError):
        RetainedGold3ReviewSource(tmp_path).read_review(identity)


@pytest.mark.parametrize("version", ["3.0.0", "4.0.0"])
def test_exact_native_output_readers_produce_actual_two_lane_agreement(selection, version):
    output = fixture_output(version)
    result = score_dev30_output(selection, **arguments(output))
    assert result.candidate.output_schema_version == version
    assert result.candidate.pilot_decision_class_agreement == 1.0
    assert result.accepted.pilot_decision_class_agreement == 1.0
    assert result.authored_annotation_status == "draft"
    assert all(item.value is None and item.reason for item in result.unavailable_metrics)
    other = arguments(output)
    other.update(case_id="fire-smoke-room-01.duplicate", scenario_version="r2")
    assert score_dev30_output(selection, **other).candidate.pilot_decision_class_agreement == 0.0


def test_fallback_policy_failure_and_missing_do_not_manufacture_accepted_content(selection):
    output = fixture_output("4.0.0")
    values = arguments(output)
    values.update(accepted_output=None, execution_status="policy_terminal")
    result = score_dev30_output(selection, **values)
    assert result.candidate.pilot_decision_class_agreement == 1.0
    assert result.accepted.pilot_decision_class_agreement is None
    assert result.accepted.unavailable_reason
    values = arguments(output)
    values.update(execution_status="failed", retry_of_run_id="original-failed-attempt")
    result = score_dev30_output(selection, **values)
    assert result.retry_of_run_id == "original-failed-attempt"
    assert result.candidate.pilot_decision_class_agreement == 1.0
    assert result.accepted.pilot_decision_class_agreement is None
    assert result.accepted.observed_decision == "human_handoff"
    for status in ("missing_or_unexecuted", "pending", "timeout", "cancelled"):
        values.update(run_id=None, incident_id=None, expected_basis=None, candidate=None,
                      accepted_output=None, execution_status=status, acceptance_outcome=None)
        missing = score_dev30_output(selection, **values)
        assert missing.execution_status == status
        assert missing.candidate.pilot_decision_class_agreement is None
        assert missing.accepted.pilot_decision_class_agreement is None
        assert missing.candidate.unavailable_reason and missing.accepted.unavailable_reason


def test_unavailable_original_basis_retains_observation_without_score(selection):
    output = fixture_output("3.0.0")
    values = arguments(output)
    values["expected_basis"] = None
    result = score_dev30_output(selection, **values)
    assert result.candidate.observed_decision == "human_handoff"
    assert result.candidate.pilot_decision_class_agreement is None
    assert result.candidate.unavailable_reason == "independent_original_basis_unavailable"


def test_cross_run_and_inconsistent_acceptance_are_rejected(selection):
    output = fixture_output("3.0.0")
    values = arguments(output)
    values["run_id"] = "different-run"
    with pytest.raises(ScoringInputError):
        score_dev30_output(selection, **values)
    values = arguments(output)
    values["acceptance_outcome"] = "accepted_recommendation"
    with pytest.raises(ScoringInputError):
        score_dev30_output(selection, **values)


def test_action_source_membership_is_not_action_semantic_correctness(selection):
    _environment, document, *_ = raw_setup()
    output = parse_common_output(document)
    values = arguments(output)
    values.update(case_id="fire-smoke-room-01.duplicate", scenario_version="r2",
                  acceptance_outcome="accepted_recommendation")
    result = score_dev30_output(selection, **values)
    assert result.candidate.proposed_action_count == len(output.proposed_actions)
    assert result.candidate.action_sop_membership
    # The legacy fixture's SOP is not silently relabeled as the selected SOP2 source.
    assert not all(item.belongs_to_selected_source for item in result.candidate.action_sop_membership)
    assert next(item for item in result.unavailable_metrics if item.metric == "action_semantic_correctness").value is None
    trace = result.candidate.traceability
    assert trace is not None
    actions = tuple(component for component in trace.components if component.kind == "action")
    assert len(actions) == len(output.proposed_actions)
    for retained, original in zip(actions, output.proposed_actions, strict=True):
        assert retained.action_id == original.action_id
        assert retained.evidence_references == tuple(ref.model_dump(mode="json") for ref in original.evidence_refs)
        assert retained.sop_citations == tuple(ref.model_dump(mode="json") for ref in original.sop_refs)
    assert trace.independent_source_findings is None and trace.independent_source_findings_reason
    assert trace.semantic_traceability is None and trace.semantic_traceability_reason


@pytest.mark.parametrize("version", ["3.0.0", "4.0.0"])
def test_traceability_retains_exact_output_refs_and_handoff_question(selection, version):
    output = fixture_output(version)
    result = score_dev30_output(selection, **arguments(output),
                                trace_id="original-trace", config_id="original-config")
    assert result.original_trace_id == "original-trace"
    assert result.original_config_id == "original-config"
    trace = result.candidate.traceability
    assert trace is not None
    assert trace.normalized_output_sha256 == sha256(typed_bytes(output)).hexdigest()
    assert trace.original_basis == output.basis
    assert trace.observed_handoff
    assert trace.operator_decision_requested == output.terminal.operator_decision_requested
    assert trace.components[0].evidence_references == tuple(
        ref.model_dump(mode="json") for ref in output.assessment.claims[0].evidence_refs)
    assert trace.independent_source_findings is None
    assert result.source_profile_sha256 == selection.cases[
        (result.scenario_instance_id, result.scenario_version)].source_profile_sha256


def test_rejected_candidate_state_items_remain_output_declarations(selection):
    output = fixture_output("4.0.0")
    values = arguments(output)
    values.update(accepted_output=None, acceptance_outcome="rejected", execution_status="failed")
    result = score_dev30_output(selection, **values)
    trace = result.candidate.traceability
    assert trace is not None
    assert trace.declared_state_conflicts == tuple(
        item.model_dump(mode="json") for item in output.unresolved_conflicts)
    assert trace.declared_state_missing_items == tuple(
        item.model_dump(mode="json") for item in output.mandatory_missing_information)
    assert trace.independent_source_findings is None
    assert result.accepted.traceability is None


async def test_observed_projection_retains_original_source_requirements_without_creating_labels(selection):
    from test_dev30_source_observations import raw_owner, read

    owner, _, _, _ = await raw_owner("off")
    await read(owner, "source.sop.evaluate", "sop-main")
    receipts = owner.source_receipts
    for receipt in receipts:
        assert await owner.verify_receipt(receipt.receipt_id) == receipt
    # Isolated projection fixture, not an archive or a substitute for owned inspection.
    record = SimpleNamespace(
        run_id=owner.context.run_id, incident_id=owner.context.incident_id,
        trace_id=owner.context.trace_id, config_id="fixture-config", dt_condition="off",
        scenario_instance_id="fire-corridor-smoke-01.clean", scenario_version="r1",
        execution_status="failed", retry_of_run_id=None, acceptance_basis=None, terminal_outcome=None,
    )
    attempt = cast(ObservedNativeAttempt, SimpleNamespace(
        record=record, acceptance=None, source_receipts=receipts))
    result = score_dev30_observed_attempt(attempt, selection)
    assert result.candidate.pilot_decision_class_agreement is None
    assert result.accepted.pilot_decision_class_agreement is None
    assert result.original_source_observations
    retained = result.original_source_observations[0]
    assert retained.original_receipt == receipts[0].model_dump(mode="json")
    assert retained.normalized_artifact_sha256 == sha256(typed_bytes(receipts[0].observation.artifact)).hexdigest()
    assert not retained.selected_for_original_acceptance
    assert retained.semantic_authority is None and retained.semantic_authority_reason
    record.dt_condition = "on"
    with pytest.raises(ScoringInputError, match="condition"):
        score_dev30_observed_attempt(attempt, selection)


def test_policy_terminal_cannot_reuse_historical_accepted_answer_score(selection):
    output = fixture_output("4.0.0")
    # Isolated projection fixture, not a constructed B4 archive or owner proof.
    acceptance = SimpleNamespace(candidate=output,
        context=SimpleNamespace(basis=output.basis, source_receipt_ids=()),
        result=SimpleNamespace(output=output, outcome="human_handoff"))
    record = SimpleNamespace(
        run_id=output.run_id, incident_id=output.incident_id,
        trace_id="historical-trace", config_id="historical-config", dt_condition="off",
        scenario_instance_id="fire-corridor-smoke-01.clean", scenario_version="r1",
        execution_status="completed", retry_of_run_id=None, acceptance_basis=output.basis,
        terminal_outcome="policy_handoff",
    )
    attempt = cast(ObservedNativeAttempt, SimpleNamespace(
        record=record, acceptance=acceptance, source_receipts=()))
    result = score_dev30_observed_attempt(attempt, selection)
    assert result.original_terminal_outcome == "policy_handoff"
    assert result.acceptance_outcome == "human_handoff"
    assert result.candidate.pilot_decision_class_agreement == 1.0
    assert result.accepted.observed_decision == "human_handoff"
    assert result.accepted.pilot_decision_class_agreement is None
    assert result.accepted.unavailable_reason == "historical_acceptance_is_not_policy_handoff_terminal_content"
