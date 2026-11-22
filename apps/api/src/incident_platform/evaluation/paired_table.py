"""Read-only table projection for ADR0029 paired arithmetic.

The projection adds no arithmetic, authority, serialization format or reporting
claim. It exposes every accepted report field needed by a presentation layer while
preserving unavailable and not-comparable rows.
"""

from dataclasses import dataclass

from incident_platform.evaluation.paired_dev import (
    Attempt,
    Cell,
    Pair,
    PairedAnalysis,
    Reservation,
    Value,
    analyze_paired_dev,
)


@dataclass(frozen=True)
class PairedSummaryRow:
    suite_id: str
    batch_id: str
    policy_version: str
    provenance: str
    left_arm: str
    right_arm: str
    repetitions: int
    retry_policy_id: str
    max_retries: int
    retryable_failure_classes: tuple[str, ...]
    metric_id: str
    metric_kind: str
    unit: str
    direction: str
    currency: str | None
    expected_pairs: int
    available_pairs: int
    primary_status: str
    mean_effect: float | None
    interval_low: float | None
    interval_high: float | None
    interval_status: str | None
    interval_interpretation: str | None
    unavailable_reasons: tuple[str, ...]
    report_scope: str
    source_authority: str
    statistical_tests: str


@dataclass(frozen=True)
class PairedCellRow:
    base_id: str
    condition: str
    repetition: int
    factor_status: str
    factor_reason: str
    left_run_id: str | None
    right_run_id: str | None
    left_value: Value
    right_value: Value
    left_contributing_attempts: int
    right_contributing_attempts: int
    left_missing_measurements: int
    right_missing_measurements: int
    difference_right_minus_left: float | None
    unavailable_reasons: tuple[str, ...]


@dataclass(frozen=True)
class PairedBaseRow:
    base_id: str
    scenario_version: str
    effect: float
    leave_one_base_out_effect: float


@dataclass(frozen=True)
class PairedAttemptRow:
    """One retained attempt; failed retries are never hidden behind the final tip."""

    base_id: str
    condition: str
    repetition: int
    arm: str
    run_id: str
    retry_of_run_id: str | None
    status: str
    failure_class: str | None
    measurement: Value


@dataclass(frozen=True)
class PairedReservationRow:
    """One admitted but not yet observed attempt; never reported as a failure or zero."""

    base_id: str
    condition: str
    repetition: int
    arm: str
    run_id: str
    retry_of_run_id: str | None


@dataclass(frozen=True)
class PairedAnalysisTables:
    summary: PairedSummaryRow
    cells: tuple[PairedCellRow, ...]
    bases: tuple[PairedBaseRow, ...]
    attempts: tuple[PairedAttemptRow, ...]
    reservations: tuple[PairedReservationRow, ...]


def project_paired_analysis_tables(report: PairedAnalysis) -> PairedAnalysisTables:
    """Project a reproducible accepted analysis without dropping unavailable rows."""
    checked = PairedAnalysis.model_validate(report)
    if checked != analyze_paired_dev(checked.input):
        raise ValueError("paired table input differs from reproducible ADR0029 arithmetic")

    bootstrap = checked.bootstrap
    metric = checked.input.metric
    input_cells = {cell.key: cell for cell in checked.input.cells}
    scenario_versions = {
        base.base_id: base.scenario_version for base in checked.input.bases
    }
    return PairedAnalysisTables(
        summary=PairedSummaryRow(
            suite_id=checked.input.suite_id,
            batch_id=checked.input.batch_id,
            policy_version=checked.input.policy_version,
            provenance=checked.input.provenance,
            left_arm=checked.input.left_arm,
            right_arm=checked.input.right_arm,
            repetitions=checked.input.repetitions,
            retry_policy_id=checked.input.retry_policy.policy_id,
            max_retries=checked.input.retry_policy.max_retries,
            retryable_failure_classes=(
                checked.input.retry_policy.retryable_failure_classes
            ),
            metric_id=metric.metric_id,
            metric_kind=metric.kind,
            unit=metric.unit,
            direction=metric.direction,
            currency=metric.currency,
            expected_pairs=checked.expected_pairs,
            available_pairs=checked.available_pairs,
            primary_status=checked.primary_status,
            mean_effect=checked.mean_effect,
            interval_low=None if bootstrap is None else bootstrap.low,
            interval_high=None if bootstrap is None else bootstrap.high,
            interval_status=None if bootstrap is None else bootstrap.distribution_status,
            interval_interpretation=None if bootstrap is None else bootstrap.interpretation,
            unavailable_reasons=checked.unavailable_reasons,
            report_scope=checked.report_scope,
            source_authority=checked.source_authority,
            statistical_tests=checked.statistical_tests,
        ),
        cells=tuple(
            _cell_row(
                pair,
                input_cells.get((pair.base_id, pair.condition, pair.repetition)),
            )
            for pair in checked.pairs
        ),
        bases=tuple(
            PairedBaseRow(
                base_id=base.base_id,
                scenario_version=scenario_versions[base.base_id],
                effect=base.effect,
                leave_one_base_out_effect=base.leave_one_base_out_effect,
            )
            for base in checked.base_effects
        ),
        attempts=tuple(
            row
            for cell in checked.input.cells
            for row in _attempt_rows(cell, checked.input.left_arm, checked.input.right_arm)
        ),
        reservations=tuple(
            row
            for cell in checked.input.cells
            for row in _reservation_rows(
                cell, checked.input.left_arm, checked.input.right_arm
            )
        ),
    )


def _cell_row(pair: Pair, cell: Cell | None) -> PairedCellRow:
    """Build one row while keeping a declared-but-absent cell visible."""
    return PairedCellRow(
        base_id=pair.base_id,
        condition=pair.condition,
        repetition=pair.repetition,
        factor_status="unavailable" if cell is None else cell.factor_status,
        factor_reason="declared cell absent" if cell is None else cell.factor_reason,
        left_run_id=pair.left_run_id,
        right_run_id=pair.right_run_id,
        left_value=pair.left_value,
        right_value=pair.right_value,
        left_contributing_attempts=pair.left_contributing_attempts,
        right_contributing_attempts=pair.right_contributing_attempts,
        left_missing_measurements=pair.left_missing_measurements,
        right_missing_measurements=pair.right_missing_measurements,
        difference_right_minus_left=pair.difference_right_minus_left,
        unavailable_reasons=pair.unavailable_reasons,
    )


def _attempt_rows(cell: Cell, left_arm: str, right_arm: str) -> tuple[PairedAttemptRow, ...]:
    def project(arm: str, attempt: Attempt) -> PairedAttemptRow:
        return PairedAttemptRow(
            base_id=cell.base_id,
            condition=cell.condition,
            repetition=cell.repetition,
            arm=arm,
            run_id=attempt.run_id,
            retry_of_run_id=attempt.retry_of_run_id,
            status=attempt.status,
            failure_class=attempt.failure_class,
            measurement=attempt.measurement,
        )

    return (
        *(project(left_arm, attempt) for attempt in cell.left.attempts),
        *(project(right_arm, attempt) for attempt in cell.right.attempts),
    )


def _reservation_rows(
    cell: Cell, left_arm: str, right_arm: str
) -> tuple[PairedReservationRow, ...]:
    def project(arm: str, reservation: Reservation) -> PairedReservationRow:
        return PairedReservationRow(
            base_id=cell.base_id,
            condition=cell.condition,
            repetition=cell.repetition,
            arm=arm,
            run_id=reservation.run_id,
            retry_of_run_id=reservation.retry_of_run_id,
        )

    return tuple(
        project(arm, reservation)
        for arm, reservation in (
            (left_arm, cell.left.in_flight),
            (right_arm, cell.right.in_flight),
        )
        if reservation is not None
    )
