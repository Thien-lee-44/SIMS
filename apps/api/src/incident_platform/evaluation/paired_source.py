"""Fresh common-archive efficiency inputs for ADR0029's unchanged arithmetic lane.

No serialized authority, scorer, model invocation, archive modification or runner
is introduced here. Original source verification may require the independently
installed B2 store and deterministic in-process assessor; neither is replaced by
caller-provided verification objects. Returned arithmetic records retain their
explicit non-authoritative provenance even after this constructor succeeds.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.evaluation.paired_dev import (
    POLICY,
    ArmCell,
    Attempt,
    Base,
    Cell,
    Metric,
    PairedInput,
    Reservation,
    RetryPolicy,
    Value,
)
from incident_platform.experiments.common_archive import VerifiedCommonExport, verify_common_export
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import CommonAttemptEnvironment
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    RunRecordV5,
    require_single_agent_producer,
)
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.scenario.catalog import select_catalog_release
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

EfficiencyMetric = Literal[
    "actual_llm_calls",
    "actual_input_tokens",
    "actual_output_tokens",
    "cumulative_attempt_duration_ms",
]
_FIELDS = {
    "actual_llm_calls": "llm_calls",
    "actual_input_tokens": "input_tokens",
    "actual_output_tokens": "output_tokens",
}
Key = tuple[str, EvidenceVariant, int]


def _plan(value: FrozenCommonPlan) -> tuple[FrozenCommonPlan, tuple[Base, ...], int]:
    plan = FrozenCommonPlan.model_validate(source_snapshot(value))
    bases: dict[str, str] = {}
    keys: set[tuple[str, EvidenceVariant, int, str]] = set()
    retries = plan.configs[0].common_factors.inference.retry
    for config in plan.configs:
        # This rejects model-backed assessors/role runners before archive or owner access.
        require_single_agent_producer(config)
        case = config.scenario
        if case.scenario_id in bases and bases[case.scenario_id] != case.scenario_version:
            raise ValueError("one exact source revision per independent base is required")
        bases[case.scenario_id] = case.scenario_version
        keys.add(
            (case.scenario_id, case.evidence_variant, config.repetition_index, config.configuration)
        )
        if typed_bytes(config.common_factors.inference.retry) != typed_bytes(retries):
            raise ValueError("paired arithmetic requires one exact frozen retry policy")
    repetitions = max(c.repetition_index for c in plan.configs)
    if len(bases) != 8 or not 1 <= repetitions <= 20:
        raise ValueError("paired DEV source construction requires eight bases and 1-20 repetitions")
    expected = {
        (base, condition, repetition, arm)
        for base in bases
        for condition in EVIDENCE_VARIANTS
        for repetition in range(1, repetitions + 1)
        for arm in ("B1", "B2")
    }
    if keys != expected:
        raise ValueError("expected plan must explicitly include both arms and all six conditions")
    return (
        plan,
        tuple(Base(base_id=base, scenario_version=bases[base]) for base in sorted(bases)),
        repetitions,
    )


def _measurement(record: RunRecordV5, metric: EfficiencyMetric) -> Value:
    if metric == "cumulative_attempt_duration_ms":
        value: int | None = record.duration_ms
        reason = None
    else:
        observed = getattr(record.usage, _FIELDS[metric])
        value, reason = observed.value, observed.reason
    if value is not None and value > 10**12:
        raise ValueError("actual measurement exceeds the unchanged paired arithmetic bound")
    return Value(value=None if value is None else float(value), unavailable_reason=reason)


def _arm(
    records: tuple[RunRecordV5, ...], pending: ReservedAttempt | None, metric: EfficiencyMetric
) -> ArmCell:
    # Adapter-only classification: source timeout remains identifiable through
    # failure_class/run_id and original bytes. The arithmetic wire has no new enum.
    return ArmCell(
        attempts=tuple(
            Attempt(
                run_id=r.run_id,
                retry_of_run_id=r.retry_of_run_id,
                status="failed" if r.execution_status == "timeout" else r.execution_status,
                failure_class=r.failure_class,
                measurement=_measurement(r, metric),
            )
            for r in records
        ),
        in_flight=None
        if pending is None
        else Reservation(
            run_id=pending.run_id,
            retry_of_run_id=pending.retry_of_run_id,
        ),
    )


def _factor_status(
    left: ExperimentConfigV5,
    right: ExperimentConfigV5,
    lrecords: tuple[RunRecordV5, ...],
    rrecords: tuple[RunRecordV5, ...],
) -> tuple[Literal["declared_aligned", "unverified", "not_comparable"], str]:
    if (
        typed_bytes(left.common_factors) != typed_bytes(right.common_factors)
        or typed_bytes(left.randomness) != typed_bytes(right.randomness)
        or typed_bytes(left.scenario) != typed_bytes(right.scenario)
    ):
        return (
            "not_comparable",
            "effective common factors, source or requested randomization differ",
        )
    # Retain all observed retry seeds: changing a retry's randomization cannot be
    # hidden by checking only the final successful tip.
    # An unknown retry cannot erase a contradiction already established by known
    # observations; it remains an availability limitation only absent a mismatch.
    observations = {
        (r.seed, r.seed_support) for r in (*lrecords, *rrecords) if r.seed_support != "unknown"
    }
    if len(observations) > 1:
        return "not_comparable", "observed seed or support differs across retained attempts"
    if any(r.seed_support == "unknown" for r in (*lrecords, *rrecords)):
        return "unverified", "unknown observed seed support remains unknown, not a known mismatch"
    common = left.common_factors
    unresolved = any(
        f.status == "unresolved"
        for f in (
            common.tool_registry,
            common.sop,
            common.digital_twin,
            common.output,
            common.validator,
            common.evaluation,
        )
    )
    if unresolved:
        return "unverified", "unresolved shared factor or unknown observed seed support"
    return (
        "declared_aligned",
        "fresh source reconciliation and equal declarations; no provider-authenticity or quality claim",
    )


async def paired_efficiency_from_common_archive(
    directory: Path,
    *,
    expected_plan: FrozenCommonPlan,
    environment: CommonAttemptEnvironment,
    metric: EfficiencyMetric,
) -> PairedInput:
    """Construct existing arithmetic input from freshly verified original observations.

    No model-backed assessor path is admitted. An in-process dependency remains
    independently installed application code, not an archive-controlled callback.
    A real populated B2 archive still requires its actual authorized store.
    """
    if metric not in (*_FIELDS, "cumulative_attempt_duration_ms"):
        raise ValueError(
            "only registered call/token/cumulative-duration efficiency metrics are supported"
        )
    source = await _verified_efficiency_source(directory, expected_plan, environment)
    return _project_efficiency(source, metric)


@dataclass(frozen=True)
class _EfficiencySource:
    checked: VerifiedCommonExport
    plan: FrozenCommonPlan
    bases: tuple[Base, ...]
    repetitions: int


async def _verified_efficiency_source(
    directory: Path,
    expected_plan: FrozenCommonPlan,
    environment: CommonAttemptEnvironment,
) -> _EfficiencySource:
    plan, bases, repetitions = _plan(expected_plan)
    selected = select_catalog_release(
        environment.catalog,
        tuple((b.base_id, b.scenario_version) for b in bases),
    )
    if any(seed.base.split != "development" for seed in selected):
        raise ValueError(
            "paired DEV construction requires independently installed development sources"
        )
    original_plan = typed_bytes(plan)
    checked = await verify_common_export(directory, environment=environment, expected_plan=plan)
    if typed_bytes(plan) != original_plan or typed_bytes(checked.manifest.plan) != original_plan:
        raise ValueError("expected source matrix changed during independent verification")
    return _EfficiencySource(checked, plan, bases, repetitions)


def _project_efficiency(source: _EfficiencySource, metric: EfficiencyMetric) -> PairedInput:
    checked, plan, bases, repetitions = (
        source.checked,
        source.plan,
        source.bases,
        source.repetitions,
    )
    configs: dict[Key, dict[str, ExperimentConfigV5]] = defaultdict(dict)
    records: dict[str, list[RunRecordV5]] = defaultdict(list)
    for config in plan.configs:
        key = (
            config.scenario.scenario_id,
            config.scenario.evidence_variant,
            config.repetition_index,
        )
        configs[key][config.configuration] = config
    # The verifier already checks exact chronological, unbranched retry chains.
    for attempt in checked.attempts:
        records[attempt.record.config_id].append(attempt.record)
    pending = checked.manifest.in_flight
    cells = []
    for key, arms in sorted(configs.items()):
        left, right = arms["B1"], arms["B2"]
        lrecords, rrecords = tuple(records[left.config_id]), tuple(records[right.config_id])
        status, reason = _factor_status(left, right, lrecords, rrecords)
        cells.append(
            Cell(
                base_id=key[0],
                condition=key[1],
                repetition=key[2],
                factor_status=status,
                factor_reason=reason,
                left=_arm(
                    lrecords,
                    pending if pending and pending.config_id == left.config_id else None,
                    metric,
                ),
                right=_arm(
                    rrecords,
                    pending if pending and pending.config_id == right.config_id else None,
                    metric,
                ),
            )
        )
    retry = plan.configs[0].common_factors.inference.retry
    return PairedInput(
        schema_id="dev_base_paired_input",
        schema_version="1.0.0",
        policy_version=POLICY,
        provenance="declared_arithmetic_only_not_source_authorized",
        suite_id=checked.manifest.suite_id,
        batch_id=checked.manifest.batch_id,
        left_arm="B1",
        right_arm="B2",
        metric=Metric(
            metric_id=metric,
            kind="usage",
            unit="ms"
            if metric == "cumulative_attempt_duration_ms"
            else "calls"
            if metric == "actual_llm_calls"
            else "tokens",
            direction="lower_is_better",
        ),
        retry_policy=RetryPolicy(
            policy_id=retry.policy_version,
            max_retries=retry.max_attempts - 1,
            retryable_failure_classes=retry.retry_on,
        ),
        bases=bases,
        repetitions=repetitions,
        cells=tuple(cells),
    )
