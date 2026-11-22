"""Full planned-cell counts and paired diagnostic availability, without new estimators.

Original native owners resolve retry tips; this module never picks the last file,
relabels a policy stop, computes a quality effect or treats variants as independent
bases. All attempts remain in the returned rows, separately from resolved-cell counts.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from incident_platform.evaluation.dev30_scoring import DecisionLane, NativeDecisionDiagnostic
from incident_platform.experiments.dev30_campaign import (
    BASELINES,
    CONDITIONS,
    CampaignCell,
    Dev30CampaignMatrix,
)

type ObservationKey = tuple[str, str, int, str]


@dataclass(frozen=True)
class CellDecisionObservations:
    condition: str
    case_id: str
    scenario_version: str
    repetition_index: int
    configuration: str
    status: str
    attempts: tuple[NativeDecisionDiagnostic, ...]
    resolved_run_id: str | None
    resolution_reason: str | None
    config_id: str | None = None

    @property
    def key(self) -> ObservationKey:
        return self.condition, self.case_id, self.repetition_index, self.configuration


@dataclass(frozen=True)
class CellScoreCoverage:
    expected: CampaignCell
    original: CellDecisionObservations
    resolved: NativeDecisionDiagnostic | None


@dataclass(frozen=True)
class LaneCoverageCounts:
    planned_cells: int
    score_available_cells: int
    agreeing_cells: int
    disagreeing_cells: int
    unavailable_cells: int
    unavailable_reasons: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class GroupScoreCoverage:
    grouping: str
    value: str
    planned_cells: int
    retained_attempts: int
    original_cell_status_counts: tuple[tuple[str, int], ...]
    original_attempt_status_counts: tuple[tuple[str, int], ...]
    candidate: LaneCoverageCounts
    accepted: LaneCoverageCounts


@dataclass(frozen=True)
class PairedScoreCoverage:
    comparison: str
    left_key: ObservationKey
    right_key: ObservationKey
    left_resolved_run_id: str | None
    right_resolved_run_id: str | None
    candidate_values: tuple[float | None, float | None]
    accepted_values: tuple[float | None, float | None]
    candidate_pair_available: bool
    accepted_pair_available: bool
    candidate_unavailable_reason: str | None
    accepted_unavailable_reason: str | None
    factor_status: Literal["unverified"] = "unverified"
    factor_reason: str = "score observations do not independently establish effective-factor comparability"
    quality_effect: None = None
    quality_effect_reason: str = "pilot class agreement is not native full-task correctness; no new paired estimator"


@dataclass(frozen=True)
class CampaignScoreCoverage:
    model_key: str
    cells: tuple[CellScoreCoverage, ...]
    groups: tuple[GroupScoreCoverage, ...]
    pairs: tuple[PairedScoreCoverage, ...]
    planned_original_cells: int
    planned_pairs: int
    candidate_available_pairs: int
    accepted_available_pairs: int
    repeated_run_reliability: None = None
    repeated_run_reliability_reason: str = "coverage counts do not establish an approved repeated-outcome reliability estimate"
    confidence_interval: None = None
    confidence_interval_reason: str = "DEV30 is not the complete eight-base six-condition input required by the existing paired-statistics policy"


def _validate_observation(cell: CampaignCell, observation: CellDecisionObservations) -> None:
    if observation.scenario_version != cell.case.scenario_version:
        raise ValueError("score observation differs from planned scenario version")
    attempts = observation.attempts
    ids = [attempt.run_id for attempt in attempts]
    if any(run_id is None for run_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("retained score attempts need distinct original run IDs; missing cells are not attempts")
    children: set[str] = set()
    parents = {attempt.run_id: attempt.retry_of_run_id for attempt in attempts}
    for attempt in attempts:
        if (attempt.scenario_instance_id, attempt.scenario_version) != (
            cell.case.case_id, cell.case.scenario_version,
        ):
            raise ValueError("score attempt differs from the planned cell")
        if (observation.config_id is not None and attempt.original_config_id is not None
            and observation.config_id != attempt.original_config_id):
            raise ValueError("score attempt differs from independent configuration identity")
        parent = attempt.retry_of_run_id
        if parent is not None:
            if parent not in ids or parent == attempt.run_id or parent in children:
                raise ValueError("score inventory has an orphaned, self or branched retry")
            children.add(parent)
        visited: set[str] = set()
        ancestor = attempt.run_id
        while ancestor is not None:
            if ancestor in visited:
                raise ValueError("score inventory contains a retry cycle")
            visited.add(ancestor)
            ancestor = parents.get(ancestor)
        for lane in (attempt.candidate, attempt.accepted):
            score = lane.pilot_decision_class_agreement
            if score not in (None, 0.0, 1.0) or ((score is None) != (lane.unavailable_reason is not None)):
                raise ValueError("diagnostic score must retain its exact availability reason")
    if observation.resolved_run_id is not None:
        if observation.resolved_run_id not in ids or observation.resolved_run_id in children:
            raise ValueError("independently resolved attempt is absent or superseded by a retry")
        if observation.status in {"pending", "missing_or_unexecuted", "unresolved", "ingestion_unresolved"}:
            raise ValueError("unresolved or missing work cannot acquire a final score")
        if observation.resolution_reason is not None:
            raise ValueError("resolved score cannot also have an unavailable resolution reason")
    if observation.status == "missing_or_unexecuted" and attempts:
        raise ValueError("missing planned cell cannot hide retained attempts")


def _lane_value(cell: CellScoreCoverage, name: str) -> tuple[float | None, str | None]:
    if cell.resolved is None:
        return None, cell.original.resolution_reason or "original_retry_tip_unavailable"
    lane: DecisionLane = cell.resolved.candidate if name == "candidate" else cell.resolved.accepted
    return lane.pilot_decision_class_agreement, lane.unavailable_reason


def _counts(cells: tuple[CellScoreCoverage, ...], name: str) -> LaneCoverageCounts:
    values = tuple(_lane_value(cell, name) for cell in cells)
    available = tuple(value for value, _ in values if value is not None)
    reasons = Counter(reason for value, reason in values if value is None and reason is not None)
    return LaneCoverageCounts(
        len(cells), len(available), sum(value == 1.0 for value in available),
        sum(value == 0.0 for value in available), len(cells) - len(available), tuple(sorted(reasons.items())),
    )


def _group(name: str, value: str, cells: tuple[CellScoreCoverage, ...]) -> GroupScoreCoverage:
    attempts = tuple(attempt for cell in cells for attempt in cell.original.attempts)
    return GroupScoreCoverage(
        name, value, len(cells), len(attempts),
        tuple(sorted(Counter(cell.original.status for cell in cells).items())),
        tuple(sorted(Counter(attempt.execution_status for attempt in attempts).items())),
        _counts(cells, "candidate"), _counts(cells, "accepted"),
    )


def _pair(name: str, left: CellScoreCoverage, right: CellScoreCoverage) -> PairedScoreCoverage:
    lc, lcr = _lane_value(left, "candidate")
    rc, rcr = _lane_value(right, "candidate")
    la, lar = _lane_value(left, "accepted")
    ra, rar = _lane_value(right, "accepted")
    # Retain why either side is unavailable; two nulls never establish equality.
    candidate_reason = "; ".join(reason for reason in (lcr, rcr) if reason) or None
    accepted_reason = "; ".join(reason for reason in (lar, rar) if reason) or None
    return PairedScoreCoverage(
        name, left.original.key, right.original.key,
        left.original.resolved_run_id, right.original.resolved_run_id,
        (lc, rc), (la, ra), lc is not None and rc is not None, la is not None and ra is not None,
        candidate_reason, accepted_reason,
    )


def summarize_dev30_scores(
    matrix: Dev30CampaignMatrix, observations: tuple[CellDecisionObservations, ...],
) -> CampaignScoreCoverage:
    """Fill the entire prospective matrix; count only explicitly resolved final tips.

    This does not replace native plan/config/source verification or retry ownership.
    The caller supplies the original owner's resolution; absent/uncertain tips remain
    null even if earlier attempts had a score. All attempt rows remain available.
    """
    expected = {(cell.condition, *cell.key): cell for cell in matrix.cells}
    supplied = {observation.key: observation for observation in observations}
    if len(supplied) != len(observations) or not set(supplied) <= set(expected):
        raise ValueError("score inventory repeats a cell or contains an unplanned cell")
    cells = []
    for key, cell in expected.items():
        observation = supplied.get(key, CellDecisionObservations(
            cell.condition, cell.case.case_id, cell.case.scenario_version,
            cell.repetition_index, cell.configuration, "missing_or_unexecuted", (), None,
            "planned_cell_has_no_retained_attempt",
        ))
        _validate_observation(cell, observation)
        resolved = next((attempt for attempt in observation.attempts
                         if attempt.run_id == observation.resolved_run_id), None)
        cells.append(CellScoreCoverage(cell, observation, resolved))
    retained = tuple(cells)
    groups = [_group("campaign", matrix.model_key, retained)]
    for condition in CONDITIONS:
        for baseline in BASELINES:
            selected = tuple(cell for cell in retained if
                             cell.expected.condition == condition and cell.expected.configuration == baseline)
            groups.append(_group("condition_and_configuration", f"{condition}/{baseline}", selected))
    for family in sorted({cell.expected.case.family for cell in retained}):
        groups.append(_group("family", family, tuple(cell for cell in retained if cell.expected.case.family == family)))
    for variant in sorted({cell.expected.case.evidence_variant for cell in retained}):
        groups.append(_group("evidence_variant", variant,
                             tuple(cell for cell in retained if cell.expected.case.evidence_variant == variant)))
    indexed = {cell.original.key: cell for cell in retained}
    pairs = []
    for case in matrix.cases:
        for repetition in matrix.repetitions:
            for baseline in BASELINES:
                pairs.append(_pair("DT_off_to_on_same_baseline",
                    indexed[("off", case.case_id, repetition, baseline)],
                    indexed[("on", case.case_id, repetition, baseline)]))
            for condition in CONDITIONS:
                for left, right in (("B1", "B2"), ("B2", "B3"), ("B3", "B4")):
                    pairs.append(_pair(f"{condition}/{left}_to_{right}",
                        indexed[(condition, case.case_id, repetition, left)],
                        indexed[(condition, case.case_id, repetition, right)]))
    return CampaignScoreCoverage(
        matrix.model_key, retained, tuple(groups), tuple(pairs), len(retained), len(pairs),
        sum(pair.candidate_pair_available for pair in pairs),
        sum(pair.accepted_pair_available for pair in pairs),
    )
