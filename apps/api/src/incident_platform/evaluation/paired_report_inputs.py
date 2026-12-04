"""Build paired report inputs from a saved batch and its matching plan."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.evaluation.paired_run_stats import (
    MEASURED_ATTEMPT_FAILED,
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
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.run_tool_cases import CommonAttemptEnvironment
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunRecord,
    SourceToolRunSettings,
    require_single_agent_producer,
)
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import (
    FACTOR_IDENTITY_MISSING,
    RUN_TIMED_OUT,
    SEED_UNKNOWN,
)
from incident_platform.experiments.storage.tool_run_archive import (
    VerifiedCommonExport,
    verify_common_export,
)
from incident_platform.scenario.catalog import select_scenario_inputs
from incident_platform.scenario.model import SAMPLE_CASE_GROUP, EvidenceVariant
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


def _plan(value: SourceToolRunPlan) -> tuple[SourceToolRunPlan, tuple[Base, ...], int]:
    plan = SourceToolRunPlan.model_validate(copy_source_values(value))
    bases: dict[str, str] = {}
    keys: set[tuple[str, EvidenceVariant, int, str]] = set()
    retries = plan.configs[0].common_factors.inference.retry
    for config in plan.configs:
        # This rejects model-backed assessors/role runners before opening the archive or run store.
        require_single_agent_producer(config)
        case = config.scenario
        if case.scenario_id in bases and bases[case.scenario_id] != case.scenario_input_id:
            raise ValueError("one exact source revision per independent base is required")
        bases[case.scenario_id] = case.scenario_input_id
        keys.add(
            (case.scenario_id, case.evidence_variant, config.repetition_index, config.configuration)
        )
        if typed_bytes(config.common_factors.inference.retry) != typed_bytes(retries):
            raise ValueError("Both run groups must use the same retry policy.")
    repetitions = max(c.repetition_index for c in plan.configs)
    if len(bases) != 8 or not 1 <= repetitions <= 20:
        raise ValueError("Use eight base cases and 1 to 20 repeats.")
    expected = {
        (base, condition, repetition, arm)
        for base in bases
        for condition in EVIDENCE_VARIANTS
        for repetition in range(1, repetitions + 1)
        for arm in (B1, B2)
    }
    if keys != expected:
        raise ValueError("expected plan must explicitly include both arms and all six conditions")
    return (
        plan,
        tuple(Base(base_id=base, scenario_input_id=bases[base]) for base in sorted(bases)),
        repetitions,
    )


def _measurement(record: SourceToolRunRecord, metric: EfficiencyMetric) -> Value:
    if metric == "cumulative_attempt_duration_ms":
        value: int | None = record.duration_ms
        reason = None
    else:
        observed = getattr(record.usage, _FIELDS[metric])
        value, reason = observed.value, observed.reason
    if value is not None and value > 10**12:
        raise ValueError("The measurement exceeds the limit for paired runs.")
    return Value(value=None if value is None else float(value), unavailable_reason=reason)


def _arm(
    records: tuple[SourceToolRunRecord, ...], reservation: ReservedAttempt | None, metric: EfficiencyMetric
) -> ArmCell:
    # Adapter-only classification: source timeout remains identifiable through
    # failure_class/run_id and original bytes. The arithmetic wire has no new enum.
    return ArmCell(
        attempts=tuple(
            Attempt(
                run_id=r.run_id,
                retry_of_run_id=r.retry_of_run_id,
                status=MEASURED_ATTEMPT_FAILED if r.execution_status == RUN_TIMED_OUT else r.execution_status,
                failure_class=r.failure_class,
                measurement=_measurement(r, metric),
            )
            for r in records
        ),
        in_flight=None
        if reservation is None
        else Reservation(
            run_id=reservation.run_id,
            retry_of_run_id=reservation.retry_of_run_id,
        ),
    )


def _factor_status(
    left: SourceToolRunSettings,
    right: SourceToolRunSettings,
    lrecords: tuple[SourceToolRunRecord, ...],
    rrecords: tuple[SourceToolRunRecord, ...],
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
    # Keep all observed retry seeds: changing a retry's randomization cannot be
    # hidden by checking only the final successful tip.
    # An unknown retry cannot erase a contradiction already established by known
    # observations; it remains an availability limitation only absent a mismatch.
    observations = {
        (r.seed, r.seed_support) for r in (*lrecords, *rrecords) if r.seed_support != SEED_UNKNOWN
    }
    if len(observations) > 1:
        return "not_comparable", "The saved attempts have different random seeds or seed support."
    if any(r.seed_support == SEED_UNKNOWN for r in (*lrecords, *rrecords)):
        return "unverified", "Seed support is unknown for at least one saved attempt."
    common = left.common_factors
    unresolved = any(
        f.status == FACTOR_IDENTITY_MISSING
        for f in (
            common.tool_registry,
            common.sop,
            common.digital_twin,
            common.validator,
            common.evaluation,
        )
    )
    if unresolved:
        return "unverified", "At least one run setting could not be checked."
    return (
        "declared_aligned",
        "The source files were checked again and both runs declared the same settings.",
    )


async def paired_efficiency_from_common_archive(
    directory: Path,
    *,
    expected_plan: SourceToolRunPlan,
    environment: CommonAttemptEnvironment,
    metric: EfficiencyMetric,
) -> PairedInput:
    """Construct existing arithmetic input from checked again original observations.

    No model-backed assessor path is admitted. An in-process dependency remains
    independently installed application code, not an archive-controlled callback.
    A real populated B2 archive still requires its actual authorized store.
    """
    if metric not in (*_FIELDS, "cumulative_attempt_duration_ms"):
        raise ValueError(
            "only registered call/token/cumulative-duration efficiency metrics are supported"
        )
    source = await _verified_efficiency_source(directory, expected_plan, environment)
    return _build_paired_metric_input(source, metric)


@dataclass(frozen=True)
class _CheckedBatchInputs:
    checked: VerifiedCommonExport
    plan: SourceToolRunPlan
    bases: tuple[Base, ...]
    repetitions: int


async def _verified_efficiency_source(
    directory: Path,
    expected_plan: SourceToolRunPlan,
    environment: CommonAttemptEnvironment,
) -> _CheckedBatchInputs:
    plan, bases, repetitions = _plan(expected_plan)
    selected = select_scenario_inputs(
        environment.catalog,
        tuple((b.base_id, b.scenario_input_id) for b in bases),
    )
    if any(seed.base.split != SAMPLE_CASE_GROUP for seed in selected):
        raise ValueError(
            "Both groups need the checked test case sources."
        )
    original_plan = typed_bytes(plan)
    checked = await verify_common_export(directory, environment=environment, expected_plan=plan)
    if typed_bytes(plan) != original_plan or typed_bytes(checked.manifest.plan) != original_plan:
        raise ValueError("expected source matrix changed during independent verification")
    return _CheckedBatchInputs(checked, plan, bases, repetitions)


def _build_paired_metric_input(source: _CheckedBatchInputs, metric: EfficiencyMetric) -> PairedInput:
    checked, plan, bases, repetitions = (
        source.checked,
        source.plan,
        source.bases,
        source.repetitions,
    )
    configs: dict[Key, dict[str, SourceToolRunSettings]] = defaultdict(dict)
    records: dict[str, list[SourceToolRunRecord]] = defaultdict(list)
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
    reservation = checked.manifest.in_flight
    cells = []
    for key, arms in sorted(configs.items()):
        left, right = arms[B1], arms[B2]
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
                    reservation if reservation and reservation.config_id == left.config_id else None,
                    metric,
                ),
                right=_arm(
                    rrecords,
                    reservation if reservation and reservation.config_id == right.config_id else None,
                    metric,
                ),
            )
        )
    retry = plan.configs[0].common_factors.inference.retry
    return PairedInput(
        schema_id="paired_case_input",
        measurement_source="provided_measurements",
        suite_id=checked.manifest.suite_id,
        batch_id=checked.manifest.batch_id,
        left_arm=B1,
        right_arm=B2,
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
