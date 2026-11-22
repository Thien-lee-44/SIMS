"""ADR0045 native output3 observations: accounting and citation overlap, not quality."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.evaluation.development_review import (
    DevelopmentReviewSource,
    ReviewInputError,
    _gold_sources,
    _verified_reviews,
)
from incident_platform.evaluation.full_output_analysis import ReviewSelection
from incident_platform.evaluation.gold import DevelopmentGoldCaseV2, InstanceKey
from incident_platform.evaluation.metrics import _grounding_metrics
from incident_platform.evaluation.paired_source import _factor_status
from incident_platform.experiments.common_archive import verify_common_export
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import (
    CommonAttemptEnvironment,
    CommonAttemptResult,
)
from incident_platform.experiments.common_usage import total_common_usage
from incident_platform.experiments.output_execution_records import require_single_agent_producer
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import RunUsage
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.output.common_model import CommonAction, CommonClaim, CommonStructuredOutput
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.development_release import DEV2_R2
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

POLICY = "native-output3-dev-observations-r1"
UNAVAILABLE = (
    (
        "task_compatibility",
        "all_step_local_sop1_profile_mismatch_no_alignment_approved_for_other_profiles",
    ),
    (
        "typed_source_finding_scores",
        "no_approved_oracle_raw_source_findings_are_not_gold2_narrative_items",
    ),
    ("decision_correctness", "no_approved_task_alignment_for_gold2_and_native_output3"),
    ("handoff_correctness", "no_approved_task_alignment_for_gold2_and_native_output3"),
    ("semantic_grounding", "citation_overlap_does_not_establish_semantic_support"),
    ("source_validation_stage_rate", "source_validation_stage_not_separately_recorded"),
    ("conflict_recall", "pilot_narrative_conflicts_are_not_representation_neutral_source_findings"),
    ("missing_information_recall", "no_independently_reviewed_typed_requirement_oracle"),
    ("sop_conformance", "no_independently_reviewed_full_task_oracle"),
    ("full_traceability", "evidence_citation_overlap_is_not_full_reference_or_semantic_coverage"),
    ("quality_effects", "incompatible_task_and_no_approved_native_quality_metric"),
)


@dataclass(frozen=True)
class Rate:
    name: str
    eligible_population: str
    numerator: int
    denominator: int
    value: float | None
    unavailable_reason: str | None


def _rate(name: str, population: str, numerator: int, denominator: int) -> Rate:
    return Rate(
        name,
        population,
        numerator,
        denominator,
        numerator / denominator if denominator else None,
        None if denominator else "empty_eligible_population",
    )


@dataclass(frozen=True)
class CitationOverlap:
    evidence_ids: tuple[str, ...]
    precision: float | None
    recall: float | None
    unavailable_reason: str | None


def _absent(reason: str) -> CitationOverlap:
    return CitationOverlap((), None, None, reason)


def _overlap(output: CommonStructuredOutput, gold: DevelopmentGoldCaseV2) -> CitationOverlap:
    # Only model-selected claims/actions; no expanded raw findings or State item metadata.
    components: tuple[CommonClaim | CommonAction, ...] = (
        *output.assessment.claims,
        *output.proposed_actions,
    )
    cited = {ref.evidence_id for item in components for ref in item.evidence_refs}
    precision, recall = _grounding_metrics(gold, cited)
    return CitationOverlap(tuple(sorted(cited)), precision, recall, None)


@dataclass(frozen=True)
class AttemptObservation:
    run_id: str
    config_id: str
    configuration: str
    retry_of_run_id: str | None
    execution_status: str
    failure_class: str | None
    original_record: bytes
    trace_path: str
    trace_sha256: str
    gold_sha256: str
    authored_gold_review_status: str
    native_adaptation_succeeded: bool | None
    semantic_all_supported: bool | None
    accepted_output_retained: bool | None
    acceptance_outcome: str | None
    candidate_overlap: CitationOverlap
    accepted_content_overlap: CitationOverlap


@dataclass(frozen=True)
class PlannedCell:
    config_id: str
    configuration: str
    status: str
    final_run_id: str | None
    in_flight_run_id: str | None
    attempt_run_ids: tuple[str, ...]


@dataclass(frozen=True)
class ObservationSummary:
    configuration: str
    planned_cells: int
    retained_attempts: int
    cell_rates: tuple[Rate, ...]
    attempt_status_counts: tuple[tuple[str, int], ...]
    failure_class_counts: tuple[tuple[str, int], ...]
    stage_rates: tuple[Rate, ...]


@dataclass(frozen=True)
class PairEligibility:
    scenario_instance_id: str
    scenario_version: str
    repetition: int
    factor_status: str
    reason: str


@dataclass(frozen=True)
class NativeDevObservations:
    policy_version: str
    scope: str
    model_quality_claim: str
    candidate_lane: str
    review_basis: str
    source_manifest_bytes_sha256: str
    review_references: tuple[tuple[str, str], ...]
    gold_references: tuple[tuple[str, str, str], ...]
    scenario_references: tuple[tuple[str, str, str], ...]
    original_configs: tuple[tuple[str, bytes], ...]
    attempts: tuple[AttemptObservation, ...]
    cells: tuple[PlannedCell, ...]
    summaries: tuple[ObservationSummary, ...]
    pair_eligibility: tuple[PairEligibility, ...]
    all_recorded_attempt_usage: RunUsage
    manifest_usage_including_reservation: RunUsage
    offline_assessments: int
    unavailable_metrics: tuple[tuple[str, str], ...]


def _row(
    attempt: CommonAttemptResult,
    gold: DevelopmentGoldCaseV2,
    digest: str,
    original: bytes,
    trace_path: str,
    trace_bytes: bytes,
) -> AttemptObservation:
    record, execution = attempt.record, attempt.execution
    adaptation, acceptance = execution.payload_adaptation, execution.acceptance
    candidate = None if adaptation is None else adaptation.output
    diagnostic = _absent("no_structurally_decodable_native_candidate")
    if candidate is not None:
        context = adaptation.scope.context if adaptation is not None else None
        if (
            context is None
            or record.final_basis is None
            or (candidate.run_id, candidate.incident_id) != (record.run_id, record.incident_id)
            or typed_bytes(candidate.basis) != typed_bytes(record.final_basis)
            or typed_bytes(candidate.basis) != typed_bytes(context.basis)
        ):
            diagnostic = _absent("candidate_not_bound_to_exact_attempt_and_final_basis")
        else:
            diagnostic = _overlap(candidate, gold)
    result = None if acceptance is None else acceptance.result
    verification = None if result is None else result.verification
    supported = (
        None
        if verification is None
        else (
            bool(verification.judgments)
            and not verification.violations
            and all(j.status == "supported" for j in verification.judgments)
        )
    )
    accepted = _absent("no_accepted_output_content")
    if result is not None and result.output is not None:
        accepted = (
            _overlap(result.output, gold)
            if record.execution_status == "completed"
            else _absent("attempt_not_completed")
        )
    return AttemptObservation(
        record.run_id,
        record.config_id,
        record.configuration,
        record.retry_of_run_id,
        record.execution_status,
        record.failure_class,
        original,
        trace_path,
        sha256(trace_bytes).hexdigest(),
        digest,
        gold.review_status,
        None if adaptation is None else adaptation.output is not None,
        supported,
        None if result is None else result.output is not None,
        None if result is None else result.outcome,
        diagnostic,
        accepted,
    )


def _cells(
    configs: tuple[tuple[str, str], ...],
    rows: tuple[AttemptObservation, ...],
    pending: ReservedAttempt | None,
) -> tuple[PlannedCell, ...]:
    """Pure projection seam for another independently verified archive adapter."""
    grouped: dict[str, list[AttemptObservation]] = defaultdict(list)
    for row in rows:
        grouped[row.config_id].append(row)
    cells = []
    for config_id, configuration in configs:
        history = grouped[config_id]
        reservation = pending if pending is not None and pending.config_id == config_id else None
        tip = history[-1] if history and reservation is None else None
        status = "pending" if reservation else tip.execution_status if tip else "missing"
        cells.append(
            PlannedCell(
                config_id,
                configuration,
                status,
                None if tip is None else tip.run_id,
                None if reservation is None else reservation.run_id,
                tuple(r.run_id for r in history),
            )
        )
    return tuple(cells)


def _summary(
    configuration: str, cells: tuple[PlannedCell, ...], rows: tuple[AttemptObservation, ...]
) -> ObservationSummary:
    selected = (
        cells
        if configuration == "all"
        else tuple(c for c in cells if c.configuration == configuration)
    )
    attempts = (
        rows
        if configuration == "all"
        else tuple(r for r in rows if r.configuration == configuration)
    )
    counts = Counter(c.status for c in selected)
    rates = tuple(
        _rate(
            status + "_planned_cell_ratio",
            "all_frozen_planned_cells",
            counts[status],
            len(selected),
        )
        for status in ("completed", "failed", "timeout", "cancelled", "missing", "pending")
    )
    stages = []
    for name, field in (
        ("native_adaptation_success", "native_adaptation_succeeded"),
        ("observed_semantic_all_supported", "semantic_all_supported"),
        ("observed_output_retention", "accepted_output_retained"),
    ):
        observed = [getattr(r, field) for r in attempts if getattr(r, field) is not None]
        stages.append(
            _rate(
                name,
                "retained_attempts_with_" + field + "_observation",
                sum(observed),
                len(observed),
            )
        )
    stages.append(
        _rate(
            "verified_attempt_trace_availability",
            "all_retained_attempts",
            len(attempts),
            len(attempts),
        )
    )
    stages.append(
        _rate(
            "resolved_cell_trace_availability",
            "all_frozen_planned_cells",
            sum(c.final_run_id is not None for c in selected),
            len(selected),
        )
    )
    return ObservationSummary(
        configuration,
        len(selected),
        len(attempts),
        rates,
        tuple(sorted(Counter(r.execution_status for r in attempts).items())),
        tuple(
            sorted(
                Counter(r.failure_class for r in attempts if r.failure_class is not None).items()
            )
        ),
        tuple(stages),
    )


def _plan(value: FrozenCommonPlan) -> FrozenCommonPlan:
    plan = FrozenCommonPlan.model_validate(source_snapshot(value))
    for config in plan.configs:
        require_single_agent_producer(config)
    arms = {c.configuration for c in plan.configs}
    repetitions = {c.repetition_index for c in plan.configs}
    keys = {
        (
            c.scenario.scenario_id,
            c.scenario.scenario_version,
            c.scenario.evidence_variant,
            c.repetition_index,
            c.configuration,
        )
        for c in plan.configs
    }
    expected = {
        (base, version, variant, repetition, arm)
        for base, version in DEV2_R2
        for variant in EVIDENCE_VARIANTS
        for repetition in repetitions
        for arm in arms
    }
    if keys != expected:
        raise ValueError("native DEV observations require the complete planned dev2-r2 matrix")
    return plan


async def observe_native_dev_archive(
    directory: Path,
    *,
    expected_plan: FrozenCommonPlan,
    environment: CommonAttemptEnvironment,
    catalog: ValidatedCatalog,
    gold_sources: Mapping[InstanceKey, bytes],
    scenario_sources: Mapping[tuple[str, str], bytes],
    selection: ReviewSelection,
    review_source: DevelopmentReviewSource,
) -> NativeDevObservations:
    """Fresh source/review reconciliation; no model dispatch, export wire or quality oracle."""
    plan = _plan(expected_plan)
    pinned_plan = typed_bytes(plan)
    selected = ReviewSelection.model_validate(selection)
    gold_bytes, scenario_bytes = dict(gold_sources), dict(scenario_sources)
    if any(type(raw) is not bytes for raw in (*gold_bytes.values(), *scenario_bytes.values())):
        raise TypeError("review sources must be original bytes")
    if {(s.base.scenario_id, s.base.scenario_version) for s in catalog} != set(DEV2_R2):
        raise ValueError("native observations require exact dev2-r2 reviewed source selection")
    cases = _gold_sources(catalog, gold_bytes, scenario_bytes)
    expected_sources = {}
    for config in plan.configs:
        seed = catalog.find(config.scenario.scenario_id, config.scenario.scenario_version)
        assert seed is not None
        expected_sources[config.config_id] = typed_bytes(
            generate_variant(seed.base, config.scenario.evidence_variant).instance
        )
    references = _verified_reviews(
        review_ids=selected.review_ids,
        source=review_source,
        rubric_version=selected.rubric_version,
        content_author_ids=selected.content_author_ids,
        cases=cases,
        gold_sources=gold_bytes,
        scenario_sources=scenario_bytes,
    )
    verified = await verify_common_export(directory, environment=environment, expected_plan=plan)
    if typed_bytes(plan) != pinned_plan or typed_bytes(verified.manifest.plan) != pinned_plan:
        raise ValueError("expected matrix changed during source verification")
    if any(
        verified.content[f"sources/{config_id}.json"] != raw
        for config_id, raw in expected_sources.items()
    ):
        raise ReviewInputError(
            "NATIVE_SCENARIO_SOURCE", "archive differs from independently reviewed source"
        )
    rows = tuple(
        _row(
            a,
            cases[(a.record.scenario_instance_id, a.record.scenario_version)],
            sha256(
                gold_bytes[(a.record.scenario_instance_id, a.record.scenario_version)]
            ).hexdigest(),
            verified.content[path],
            a.record.artifact_refs.trace,
            verified.content[a.record.artifact_refs.trace],
        )
        for a, path in zip(verified.attempts, verified.manifest.runs, strict=True)
    )
    cells = _cells(
        tuple((c.config_id, c.configuration) for c in plan.configs),
        rows,
        verified.manifest.in_flight,
    )
    by_config = {c.config_id: c for c in plan.configs}
    histories = {
        c.config_id: tuple(a.record for a in verified.attempts if a.record.config_id == c.config_id)
        for c in plan.configs
    }
    pairs = []
    grouped: dict[tuple[str, str, int], dict[str, str]] = defaultdict(dict)
    for config in plan.configs:
        grouped[
            (
                config.scenario.scenario_instance_id,
                config.scenario.scenario_version,
                config.repetition_index,
            )
        ][config.configuration] = config.config_id
    cell_by_id = {c.config_id: c for c in cells}
    for key, arms in sorted(grouped.items()):
        if set(arms) != {"B1", "B2"} or any(
            cell_by_id[c].status in {"missing", "pending"} for c in arms.values()
        ):
            status, reason = "unavailable", "missing_arm_or_unresolved_planned_cell"
        else:
            left, right = arms["B1"], arms["B2"]
            status, reason = _factor_status(
                by_config[left], by_config[right], histories[left], histories[right]
            )
        pairs.append(PairEligibility(*key, status, reason))
    return NativeDevObservations(
        POLICY,
        "provisional_automated_dev_observations",
        "not_established",
        "native_bound_candidate_citation_overlap_r1_including_rejected",
        "automated_dev",
        sha256(verified.content["manifest.json"]).hexdigest(),
        references,
        tuple((key[0], key[1], sha256(raw).hexdigest()) for key, raw in sorted(gold_bytes.items())),
        tuple(
            (key[0], key[1], sha256(raw).hexdigest()) for key, raw in sorted(scenario_bytes.items())
        ),
        tuple((c.config_id, verified.content[f"configs/{c.config_id}.json"]) for c in plan.configs),
        rows,
        cells,
        tuple(
            _summary(arm, cells, rows)
            for arm in ("all", *sorted({c.configuration for c in plan.configs}))
        ),
        tuple(pairs),
        total_common_usage(tuple(a.record.usage for a in verified.attempts)),
        verified.manifest.total_attempt_usage,
        verified.offline_assessments,
        UNAVAILABLE,
    )
