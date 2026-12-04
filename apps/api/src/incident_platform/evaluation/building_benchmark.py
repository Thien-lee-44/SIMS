"""Score recorded building trials without running a simulator or a model.

Truth is evaluator-only. These records are not accepted by the analysis runtime.
"""
from collections import Counter
from typing import Annotated, Literal, Self, TypedDict

from pydantic import Field, StrictBool, model_validator

from incident_platform.buildings.design.components import Nonnegative
from incident_platform.buildings.simulation.operating_conditions import NORMAL_RUN_NAME
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evaluation.metrics import NonNegativeInt, PositiveInt
from incident_platform.experiments.storage.run_records import Sha256Hex
from incident_platform.output.full_model import FullRecord

DatasetUse = Literal["synthetic_unit_test", "readiness", "scored"]
SourceStatus = Literal["identified", "unresolved", "unavailable", "failed", "not_run"]
ComparisonKind = Literal["dt_context", "reading_policy"]
ReadingPolicy = Literal["fixed", "entropy"]


class SharedTrialInputs(FullRecord):
    """Digests identify checked bytes, not inferred equivalence or approval."""

    building_id: StableId
    physical_run_id: StableId
    model_checksum: Sha256Hex
    signal_map_checksum: Sha256Hex
    forcing_checksum: Sha256Hex
    observation_checksum: Sha256Hex | None
    reference_checksum: Sha256Hex | None
    calibration_checksum: Sha256Hex | None
    step_seconds: PositiveInt
    duration_seconds: PositiveInt
    analysis_cutoff_seconds: NonNegativeInt
    provider_settings_checksum: Sha256Hex | None
    instructions_checksum: Sha256Hex | None
    sop_checksum: Sha256Hex | None
    digital_twin_checksum: Sha256Hex | None
    tool_contract_checksum: Sha256Hex | None
    validator_checksum: Sha256Hex | None
    evaluator_checksum: Sha256Hex | None
    seed_policy_checksum: Sha256Hex | None
    retry_policy_checksum: Sha256Hex | None
    saved_read_budget: PositiveInt
    new_read_budget: NonNegativeInt
    timeout_seconds: PositiveInt

    @model_validator(mode="after")
    def _window(self) -> Self:
        if self.duration_seconds % self.step_seconds:
            raise ValueError("duration must contain whole simulation steps")
        if (self.analysis_cutoff_seconds > self.duration_seconds
                or self.analysis_cutoff_seconds % self.step_seconds):
            raise ValueError("analysis cutoff must be a recorded step within the run")
        return self


class ComparisonCell(FullRecord):
    attempt_id: StableId
    shared: SharedTrialInputs
    digital_twin_visible: StrictBool
    source_result_visible: StrictBool
    reading_policy: ReadingPolicy

    @model_validator(mode="after")
    def _visibility(self) -> Self:
        if self.source_result_visible and not self.digital_twin_visible:
            raise ValueError("the full source arm requires Digital Twin context")
        return self


class BuildingComparison(FullRecord):
    purpose: DatasetUse
    pair_id: StableId
    comparison: ComparisonKind
    cells: Annotated[tuple[ComparisonCell, ...], Field(min_length=2, max_length=3)]

    @model_validator(mode="after")
    def _cells(self) -> Self:
        if len({cell.attempt_id for cell in self.cells}) != len(self.cells):
            raise ValueError("each arm needs an independent attempt")
        variants = {(c.digital_twin_visible, c.source_result_visible, c.reading_policy)
                    for c in self.cells}
        if self.comparison == "dt_context":
            policies = {cell.reading_policy for cell in self.cells}
            if len(policies) != 1:
                raise ValueError("DT ablation keeps reading policy fixed")
            policy = self.cells[0].reading_policy
            required = {(False, False, policy), (True, False, policy), (True, True, policy)}
        else:
            required = {(True, True, "fixed"), (True, True, "entropy")}
        if variants != required or len(variants) != len(self.cells):
            raise ValueError("include each declared arm exactly once")
        return self


def check_comparison(plan: BuildingComparison) -> dict[str, object]:
    """Keep mismatched plans inspectable; never reassign or silently drop an arm."""
    first = plan.cells[0].shared
    differences = sorted({
        field for cell in plan.cells[1:] for field in SharedTrialInputs.model_fields
        if getattr(cell.shared, field) != getattr(first, field)
    })
    missing = sorted({
        field for cell in plan.cells for field in SharedTrialInputs.model_fields
        if getattr(cell.shared, field) is None
    })
    return {
        "purpose": plan.purpose, "pair_id": plan.pair_id,
        "status": "not_comparable" if differences else "unverified" if missing else "declared_aligned",
        "different_factors": differences, "missing_factors": missing,
        "artifact_bytes_verified": False,
        "execution_authorized": False,
    }


class TrialTruth(FullRecord):
    """Private evaluator truth; never put this record in detector or model context."""

    run_id: StableId
    building_id: StableId
    observation_checksum: Sha256Hex
    family: Literal["hvac", "protective_smoke"]
    expected_source: StableId
    onset_elapsed_seconds: Nonnegative | None
    event_end_elapsed_seconds: Nonnegative | None

    @model_validator(mode="after")
    def _event(self) -> Self:
        normal = self.expected_source == NORMAL_RUN_NAME
        if normal:
            if self.onset_elapsed_seconds is not None or self.event_end_elapsed_seconds is not None:
                raise ValueError("healthy controls have no injected event")
        elif (self.onset_elapsed_seconds is None or self.event_end_elapsed_seconds is None
              or self.event_end_elapsed_seconds <= self.onset_elapsed_seconds):
            raise ValueError("a fault needs a nonempty actual event interval")
        return self


class EventTime(FullRecord):
    """Wall time is provenance; latencies use one run's monotonic Start origin."""

    at: UtcTimestamp
    elapsed_seconds: Nonnegative


class SourceResult(FullRecord):
    status: SourceStatus
    source: StableId | None
    finished: EventTime | None
    reason: StableId | None
    saved_reads: NonNegativeInt | None
    new_reads: NonNegativeInt | None
    plan_status: Literal["planned", "unavailable", "not_run"]

    @model_validator(mode="after")
    def _result(self) -> Self:
        if (self.status == "identified") != (self.source is not None):
            raise ValueError("only an identified result names a source")
        if self.status == "not_run":
            if self.finished is not None or self.saved_reads is not None or self.new_reads is not None:
                raise ValueError("unrun work cannot report time or zero measured work")
        elif self.finished is None:
            raise ValueError("an attempted source search needs its recorded finish")
        if self.status in ("failed", "unavailable", "not_run") and self.reason is None:
            raise ValueError("missing or failed source search needs a reason")
        return self


class ObservedTrial(FullRecord):
    run_id: StableId
    building_id: StableId
    observation_checksum: Sha256Hex
    started_at: UtcTimestamp
    observed_until: EventTime
    planned_duration_seconds: Nonnegative
    monitoring_complete: StrictBool
    alerts: tuple[EventTime, ...]
    source_result: SourceResult
    final_response: EventTime | None
    content_review: Literal["correct", "incorrect", "unreviewed", "not_produced"]

    @model_validator(mode="after")
    def _timeline(self) -> Self:
        end = self.observed_until.elapsed_seconds
        if self.planned_duration_seconds <= 0 or end > self.planned_duration_seconds:
            raise ValueError("observation must fit a positive planned duration")
        if self.monitoring_complete and end != self.planned_duration_seconds:
            raise ValueError("complete monitoring must cover the full planned duration")
        times = [event.elapsed_seconds for event in self.alerts]
        if times != sorted(set(times)) or any(time > end for time in times):
            raise ValueError("alerts must be distinct, ordered and within observed coverage")
        if (self.final_response is None) != (self.content_review == "not_produced"):
            raise ValueError("content review must refer to an actual response")
        return self


class TrialObservations(FullRecord):
    purpose: DatasetUse
    trials: tuple[ObservedTrial, ...]


class EvaluationTruth(FullRecord):
    purpose: DatasetUse
    trials: tuple[TrialTruth, ...]


class TrialScore(TypedDict):
    run_id: str
    building_id: str
    family: str
    normal_control: bool
    monitoring_complete: bool
    observed_seconds: float
    detection: str
    alerts: int
    alerts_outside_event: int
    detection_latency_seconds: float | None
    source_score: str
    fault_reported_normal: bool
    normal_reported_fault: bool
    source_plan_unavailable: bool
    source_latency_seconds: float | None
    final_latency_seconds: float | None
    saved_reads: int | None
    new_reads: int | None
    content_review: str


def _ratio(numerator: int, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def score_trials(observed: TrialObservations, truth: EvaluationTruth) -> dict[str, object]:
    """Single-event trials; partial monitoring is censored, never a healthy/missed pass."""
    if observed.purpose != truth.purpose:
        raise ValueError("synthetic, readiness and scored records cannot mix")
    actual = {row.run_id: row for row in observed.trials}
    expected = {row.run_id: row for row in truth.trials}
    if (len(actual) != len(observed.trials) or len(expected) != len(truth.trials)
            or actual.keys() != expected.keys()):
        raise ValueError("every distinct trial needs exactly one matching truth record")
    rows: list[TrialScore] = []
    for run_id, row in actual.items():
        target = expected[run_id]
        if (row.building_id, row.observation_checksum) != (
                target.building_id, target.observation_checksum):
            raise ValueError("truth belongs to different building or observation bytes")
        onset, event_end = target.onset_elapsed_seconds, target.event_end_elapsed_seconds
        normal = target.expected_source == NORMAL_RUN_NAME
        if onset is not None and (event_end is None or event_end > row.planned_duration_seconds):
            raise ValueError("event interval lies outside the planned observation period")
        hits = [a for a in row.alerts if onset is not None and event_end is not None
                and onset <= a.elapsed_seconds < event_end]
        detection = ("false_alert" if row.alerts else "no_alert") if normal else (
            "detected" if hits else "missed" if row.monitoring_complete else "censored")
        result = row.source_result
        source_score: str = result.status
        if result.status == "identified":
            source_score = "correct" if result.source == target.expected_source else "wrong"
        rows.append({
            "run_id": run_id, "building_id": row.building_id, "family": target.family,
            "normal_control": normal, "monitoring_complete": row.monitoring_complete,
            "observed_seconds": row.observed_until.elapsed_seconds,
            "detection": detection, "alerts": len(row.alerts),
            "alerts_outside_event": 0 if normal else len(row.alerts) - len(hits),
            "detection_latency_seconds": hits[0].elapsed_seconds - onset
                if hits and onset is not None else None,
            "source_score": source_score,
            "fault_reported_normal": not normal and result.source == NORMAL_RUN_NAME,
            "normal_reported_fault": normal and result.source is not None
                and result.source != NORMAL_RUN_NAME,
            "source_plan_unavailable": result.plan_status == "unavailable",
            "source_latency_seconds": result.finished.elapsed_seconds - hits[0].elapsed_seconds
                if result.finished and hits
                and result.finished.elapsed_seconds >= hits[0].elapsed_seconds else None,
            "final_latency_seconds": row.final_response.elapsed_seconds - hits[0].elapsed_seconds
                if row.final_response and hits
                and row.final_response.elapsed_seconds >= hits[0].elapsed_seconds else None,
            "saved_reads": result.saved_reads, "new_reads": result.new_reads,
            "content_review": row.content_review,
        })
    groups: list[dict[str, object]] = []
    for building, family in sorted({(r["building_id"], r["family"]) for r in rows}):
        selected = [r for r in rows if (r["building_id"], r["family"]) == (building, family)]
        complete = [r for r in selected if r["monitoring_complete"]]
        faults = [r for r in complete if not r["normal_control"]]
        controls = [r for r in complete if r["normal_control"]]
        exposure = sum(float(r["observed_seconds"]) for r in selected if r["normal_control"])
        false_alerts = sum(int(r["alerts"]) for r in selected if r["normal_control"])
        groups.append({
            "building_id": building, "family": family, "trials": len(selected),
            "incomplete_monitoring": len(selected) - len(complete),
            "complete_fault_trials": len(faults), "complete_normal_trials": len(controls),
            "detected_faults": sum(r["detection"] == "detected" for r in faults),
            "missed_faults": sum(r["detection"] == "missed" for r in faults),
            "detection_rate": _ratio(sum(r["detection"] == "detected" for r in faults), len(faults)),
            "normal_trial_false_alert_rate": _ratio(
                sum(r["detection"] == "false_alert" for r in controls), len(controls)),
            "normal_observed_seconds": exposure, "normal_false_alerts": false_alerts,
            "false_alerts_per_normal_hour": _ratio(false_alerts, exposure / 3600),
            "fault_source_outcomes": dict(Counter(str(r["source_score"]) for r in faults)),
            "fault_reported_normal": sum(bool(r["fault_reported_normal"]) for r in faults),
            "normal_reported_fault": sum(bool(r["normal_reported_fault"]) for r in controls),
            "source_plan_unavailable": sum(bool(r["source_plan_unavailable"]) for r in selected),
        })
    return {
        "purpose": observed.purpose,
        "research_result": observed.purpose == "scored",
        "ui_acceptance_included": False, "trials": rows, "groups": groups,
    }


def comparison_bytes(plan: BuildingComparison) -> bytes:
    return write_model_json(plan)
