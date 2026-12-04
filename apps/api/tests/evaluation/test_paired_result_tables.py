from dataclasses import fields

import pytest
from test_paired_efficiency_report import make_paired_score_data

from incident_platform.contracts.baselines import B1, B2
from incident_platform.evaluation.paired_run_stats import (
    MEASURED_ATTEMPT_COMPLETED,
    MEASURED_ATTEMPT_FAILED,
    Reservation,
    analyze_paired_runs,
)
from incident_platform.evaluation.paired_run_tables import (
    PairedSummaryRow,
    build_paired_result_tables,
)


def test_complete_table_keeps_arithmetic_and_lineage() -> None:
    report = analyze_paired_runs(make_paired_score_data())
    tables = build_paired_result_tables(report)

    assert (tables.summary.suite_id, tables.summary.batch_id) == (
        report.input.suite_id,
        report.input.batch_id,
    )
    assert tables.summary.measurement_source == report.input.measurement_source
    assert tables.summary.left_arm == B1
    assert tables.summary.right_arm == B2
    assert tables.summary.repetitions == report.input.repetitions
    assert tables.summary.retry_policy_id == report.input.retry_policy.policy_id
    assert tables.summary.max_retries == report.input.retry_policy.max_retries
    assert (
        tables.summary.retryable_failure_classes
        == report.input.retry_policy.retryable_failure_classes
    )
    assert tables.summary.metric_id == "actual_llm_calls"
    assert tables.summary.expected_pairs == tables.summary.available_pairs == 48
    assert tables.summary.mean_effect == report.mean_effect == 3.5
    assert (tables.summary.interval_low, tables.summary.interval_high) == (
        report.bootstrap.low,
        report.bootstrap.high,
    )
    assert len(tables.cells) == 48 and len(tables.bases) == 8
    assert len(tables.attempts) == 96
    assert tables.reservations == ()
    assert tables.cells[0].left_run_id == report.pairs[0].left_run_id
    assert tables.cells[0].right_run_id == report.pairs[0].right_run_id
    assert tables.cells[0].difference_right_minus_left == 0
    first_cell_attempts = tuple(
        row
        for row in tables.attempts
        if (row.base_id, row.condition, row.repetition)
        == (
            tables.cells[0].base_id,
            tables.cells[0].condition,
            tables.cells[0].repetition,
        )
    )
    assert tuple((row.arm, row.run_id) for row in first_cell_attempts) == (
        (report.input.left_arm, report.input.cells[0].left.attempts[0].run_id),
        (report.input.right_arm, report.input.cells[0].right.attempts[0].run_id),
    )
    assert tables.bases == tuple(
        type(tables.bases[0])(
            base_id=row.base_id,
            scenario_input_id=report.input.bases[index].scenario_input_id,
            effect=row.effect,
            leave_one_base_out_effect=row.leave_one_base_out_effect,
        )
        for index, row in enumerate(report.base_effects)
    )


def test_unavailable_case_run_stays_in_results_without_a_full_summary() -> None:
    data = make_paired_score_data().model_copy(update={"cells": make_paired_score_data().cells[:-1]})
    tables = build_paired_result_tables(analyze_paired_runs(data))

    assert len(tables.cells) == 48
    missing = tables.cells[-1]
    assert missing.left_run_id is missing.right_run_id is None
    assert missing.difference_right_minus_left is None
    assert "missing_cell" in missing.unavailable_reasons
    assert tables.summary.primary_status == "unavailable"
    assert tables.summary.mean_effect is None
    assert tables.summary.interval_low is tables.summary.interval_high is None


def test_table_rejects_forged_analysis_and_adds_no_unapproved_summary() -> None:
    report = analyze_paired_runs(make_paired_score_data())
    with pytest.raises(ValueError, match="differs from the result calculated from its inputs"):
        build_paired_result_tables(report.model_copy(update={"mean_effect": 99.0}))

    names = {field.name for field in fields(PairedSummaryRow)}
    assert "median_effect" not in names
    assert "composite_score" not in names


def test_table_keeps_failed_retry_lineage_and_measurement_availability() -> None:
    data = make_paired_score_data()
    original = data.cells[0].left.attempts[0]
    failed = original.model_copy(
        update={
            "run_id": "failed-before-tip",
            "status": MEASURED_ATTEMPT_FAILED,
            "failure_class": "provider_error",
        }
    )
    tip = original.model_copy(update={"retry_of_run_id": failed.run_id})
    left = data.cells[0].left.model_copy(update={"attempts": (failed, tip)})
    first = data.cells[0].model_copy(update={"left": left})
    report = analyze_paired_runs(
        data.model_copy(update={"cells": (first, *data.cells[1:])})
    )

    rows = build_paired_result_tables(report).attempts
    selected = tuple(row for row in rows if row.run_id in {failed.run_id, tip.run_id})
    assert tuple(
        (row.run_id, row.retry_of_run_id, row.status, row.failure_class)
        for row in selected
    ) == (
        (failed.run_id, None, MEASURED_ATTEMPT_FAILED, "provider_error"),
        (tip.run_id, failed.run_id, MEASURED_ATTEMPT_COMPLETED, None),
    )
    assert selected[0].measurement == failed.measurement


def test_table_keeps_in_flight_reservation_separate_from_attempt_outcomes() -> None:
    data = make_paired_score_data()
    reservation = Reservation(run_id="unfinished-left-run", retry_of_run_id=None)
    left = data.cells[0].left.model_copy(
        update={"attempts": (), "in_flight": reservation}
    )
    first = data.cells[0].model_copy(update={"left": left})
    report = analyze_paired_runs(
        data.model_copy(update={"cells": (first, *data.cells[1:])})
    )

    tables = build_paired_result_tables(report)
    assert all(row.run_id != reservation.run_id for row in tables.attempts)
    assert tuple(
        (row.arm, row.run_id, row.retry_of_run_id) for row in tables.reservations
    ) == ((report.input.left_arm, reservation.run_id, None),)
