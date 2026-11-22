"""Authored offline inventory tests; fixture diagnostics are not model results."""

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from incident_platform.evaluation.dev30_score_coverage import (
    CampaignScoreCoverage,
    CellDecisionObservations,
    summarize_dev30_scores,
)
from incident_platform.evaluation.dev30_scoring import DecisionLane, NativeDecisionDiagnostic
from incident_platform.experiments.dev30_campaign import campaign_matrix

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def matrix():
    return campaign_matrix(ROOT, model_key="synthetic-inventory-only", repetitions=(1,))


def observation(cell, *, run_id="fixture-run", retry_of=None, status="completed"):
    lane = DecisionLane("4.0.0", "human_handoff", "human_handoff", 1.0, None,
                        0, (), "no_action_sop_citations")
    attempt = NativeDecisionDiagnostic(
        scenario_instance_id=cell.case.case_id, scenario_version=cell.case.scenario_version,
        run_id=run_id, retry_of_run_id=retry_of, execution_status=status,
        acceptance_outcome="human_handoff", expected_pilot_decision="human_handoff",
        expected_pilot_terminal_status="human_handoff", gold_sha256="a" * 64,
        scenario_sha256="b" * 64, sop_sha256="c" * 64,
        authored_annotation_status="draft", review_references=(), candidate=lane, accepted=lane,
        unavailable_metrics=(), original_config_id="fixture-config",
    )
    return CellDecisionObservations(
        cell.condition, cell.case.case_id, cell.case.scenario_version,
        cell.repetition_index, cell.configuration, status, (attempt,), run_id, None,
        config_id="fixture-config",
    )


def test_full_missing_matrix_keeps_all_cells_and_pairs_without_null_equality(matrix):
    result = summarize_dev30_scores(matrix, ())
    assert result.planned_original_cells == 240
    assert result.planned_pairs == 300
    assert result.candidate_available_pairs == result.accepted_available_pairs == 0
    assert all(pair.accepted_values == (None, None) for pair in result.pairs)
    assert all(not pair.accepted_pair_available and pair.accepted_unavailable_reason for pair in result.pairs)
    assert result.groups[0].accepted.planned_cells == result.groups[0].accepted.unavailable_cells == 240
    assert result.confidence_interval is None and result.repeated_run_reliability is None
    document = TypeAdapter(CampaignScoreCoverage).dump_python(result, mode="json")
    assert len(document["cells"]) == 240 and len(document["pairs"]) == 300


def test_pending_retry_retains_prior_score_but_not_resolved_cell_score(matrix):
    original = observation(matrix.cells[0])
    pending = replace(original, status="pending", resolved_run_id=None,
                      resolution_reason="original_reserved_retry_has_no_final_record")
    result = summarize_dev30_scores(matrix, (pending,))
    assert result.cells[0].original.attempts[0].candidate.pilot_decision_class_agreement == 1.0
    assert result.cells[0].resolved is None
    assert result.groups[0].retained_attempts == 1
    assert result.groups[0].candidate.score_available_cells == 0
    with pytest.raises(ValueError, match="unresolved"):
        summarize_dev30_scores(matrix, (replace(pending, resolved_run_id="fixture-run"),))


def test_final_retry_is_explicit_and_all_original_attempts_remain(matrix):
    first = observation(matrix.cells[0])
    retry = observation(matrix.cells[0], run_id="retry-run", retry_of="fixture-run")
    resolved = replace(retry, attempts=first.attempts + retry.attempts)
    result = summarize_dev30_scores(matrix, (resolved,))
    assert result.groups[0].retained_attempts == 2
    assert result.groups[0].candidate.score_available_cells == 1
    assert result.groups[0].accepted.unavailable_cells == 239
    assert result.cells[0].resolved.run_id == "retry-run"
    with pytest.raises(ValueError, match="superseded"):
        summarize_dev30_scores(matrix, (replace(resolved, resolved_run_id="fixture-run"),))


def test_pair_availability_is_separate_from_factor_comparability_and_quality(matrix):
    left = matrix.cells[0]
    right = next(cell for cell in matrix.cells if cell.key == left.key and cell.condition != left.condition)
    result = summarize_dev30_scores(matrix, (observation(left), observation(right)))
    pair = next(pair for pair in result.pairs if pair.accepted_pair_available)
    assert pair.accepted_values == (1.0, 1.0)
    assert pair.factor_status == "unverified" and pair.quality_effect is None
    assert result.accepted_available_pairs == 1


@pytest.mark.parametrize("change", [
    {"scenario_version": "wrong-version"}, {"config_id": "wrong-config"},
    {"case_id": "unplanned-case"},
])
def test_inventory_rejects_identity_drift(matrix, change):
    with pytest.raises(ValueError):
        summarize_dev30_scores(matrix, (replace(observation(matrix.cells[0]), **change),))


def test_inventory_rejects_duplicate_cells_and_cyclic_retries(matrix):
    original = observation(matrix.cells[0])
    with pytest.raises(ValueError, match="repeats"):
        summarize_dev30_scores(matrix, (original, original))
    first = replace(original.attempts[0], retry_of_run_id="retry-run")
    second = replace(first, run_id="retry-run", retry_of_run_id="fixture-run")
    with pytest.raises(ValueError, match="cycle"):
        summarize_dev30_scores(matrix, (replace(original, attempts=(first, second),
            resolved_run_id=None, resolution_reason="unresolved"),))


def test_failed_accepted_lane_retains_candidate_and_full_denominator(matrix):
    original = observation(matrix.cells[0], status="failed")
    attempt = original.attempts[0]
    failed = replace(attempt, accepted=replace(attempt.accepted,
        pilot_decision_class_agreement=None, unavailable_reason="original_attempt_not_completed"))
    result = summarize_dev30_scores(matrix, (replace(original, attempts=(failed,)),))
    assert result.groups[0].candidate.score_available_cells == 1
    assert result.groups[0].accepted.score_available_cells == 0
    assert result.groups[0].accepted.unavailable_cells == 240
    assert result.groups[0].original_attempt_status_counts == (("failed", 1),)
