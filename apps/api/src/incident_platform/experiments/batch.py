"""B1 DEV-pilot batch: plan, sequential execution and retries (issue #78).

A DEV pilot batch is development evidence for the later B1–B3 failure analysis, not a
controlled B1–B4 comparison batch (contract §2.2): it has one configuration and
its shared factors are not yet all resolved.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import MAX_STABLE_ID_LENGTH, StableId
from incident_platform.experiments.paired_records import ExperimentConfigV3
from incident_platform.experiments.pilot_records import ExperimentConfigV2
from incident_platform.experiments.records import (
    EXPERIMENT_CONFIG_SCHEMA_ID,
    RECORD_SCHEMA_VERSION,
    CommonFactors,
    ConfigurationSpecific,
    DeclaredSeedSupport,
    DerivedIdentity,
    ExperimentConfig,
    RandomnessFactor,
    ScenarioFactor,
    path_safe_id,
)
from incident_platform.experiments.runner import (
    AttemptEnvironment,
    AttemptResult,
    DuplicateAttemptIdError,
    run_b1_attempt,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.inference.port import InferencePort, InMemoryCallRecorder
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    ValidatedCatalog,
    select_catalog_release,
)
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.run import select_scenario_run

# The IncidentState canonicalizer (#83) does not cover experiment records: the PLAN-04
# §4.3 config and shared-factor projections have no implementation yet, and no committed
# contract defines the event-sequence projection. No digest is invented meanwhile.
_HASH_REASON = "not computed: the PLAN-04 §4.3 experiment-config projection is not implemented"
_SEQUENCE_REASON = "not computed: no committed contract defines the event-sequence projection"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class PlannedInstance(_FrozenModel):
    scenario_id: StableId
    scenario_version: StableId
    evidence_variant: EvidenceVariant


class PilotBatchPlan(_FrozenModel):
    """The frozen plan of one DEV pilot batch. Seeds are per repetition (§2.2)."""

    suite_id: StableId
    batch_id: StableId
    instances: Annotated[tuple[PlannedInstance, ...], Field(min_length=1)]
    repetitions: Annotated[PositiveInt, Field(le=10)]
    seed_policy: StableId
    declared_seed_support: DeclaredSeedSupport
    seeds: tuple[NonNegativeInt | None, ...]
    common_factors: CommonFactors
    prompt: PromptReference

    @model_validator(mode="after")
    def _plan_is_consistent(self) -> Self:
        violations: list[ContractViolation] = []
        if len(self.seeds) != self.repetitions:
            violations.append(
                ContractViolation(
                    "SEED_SCHEDULE_MISMATCH", ("seeds",), "declare one seed entry per repetition"
                )
            )
        if len(set(self.instances)) != len(self.instances):
            violations.append(
                ContractViolation("DUPLICATE_INSTANCE", ("instances",), "plan each instance once")
            )
        raise_violations(violations)
        return self


def _config_id(planned: PlannedInstance, repetition: int) -> str:
    """Version-aware, since a catalog may hold several versions of one scenario. When
    the readable form exceeds the stable-ID length (long but valid scenario IDs), a
    deterministic digest of it is used instead, so every catalog scenario can run."""
    readable = (
        f"{planned.scenario_id}.{planned.scenario_version}"
        f".{planned.evidence_variant}.rep{repetition}"
    )
    if len(readable) > MAX_STABLE_ID_LENGTH:
        return f"cfg-{hashlib.sha256(readable.encode()).hexdigest()[:40]}"
    return path_safe_id(readable)


def _planned_release_selections(plan: PilotBatchPlan) -> tuple[tuple[str, str], ...]:
    """ADR 0011: variants of a base share one explicitly planned revision."""
    selected: dict[str, str] = {}
    for planned in plan.instances:
        previous = selected.get(planned.scenario_id)
        if previous is not None and previous != planned.scenario_version:
            raise ReleaseSelectionError(
                "MULTIPLE_BASE_REVISIONS",
                {
                    "scenario_id": planned.scenario_id,
                    "scenario_versions": sorted((previous, planned.scenario_version)),
                },
            )
        selected[planned.scenario_id] = planned.scenario_version
    return tuple(selected.items())


def plan_configs(plan: PilotBatchPlan, catalog: ValidatedCatalog) -> tuple[ExperimentConfig, ...]:
    """One frozen configuration per (instance, repetition), in plan order.

    Derive one explicit revision per base from the complete plan, then select it from
    validated history before creating configurations or executing any instance.
    """
    selected = select_catalog_release(catalog, _planned_release_selections(plan))
    configs: list[ExperimentConfig] = []
    seen: set[str] = set()
    for planned in plan.instances:
        loaded = select_scenario_run(
            selected, planned.scenario_id, planned.scenario_version, planned.evidence_variant
        )
        instance_id = loaded.context.scenario_instance_id
        for repetition, seed in enumerate(plan.seeds, start=1):
            config_id = _config_id(planned, repetition)
            if config_id.casefold() in seen:
                raise ValueError(f"two planned runs share the config identity {config_id!r}")
            # Config IDs stay case-sensitive; their exported filenames must also
            # remain distinct on Windows/macOS, before any attempt executes.
            seen.add(config_id.casefold())
            configs.append(
                ExperimentConfig(
                    schema_id=EXPERIMENT_CONFIG_SCHEMA_ID,
                    schema_version=RECORD_SCHEMA_VERSION,
                    config_id=config_id,
                    suite_id=plan.suite_id,
                    batch_id=plan.batch_id,
                    batch_kind="dev_pilot",
                    configuration="B1",
                    repetition_index=repetition,
                    common_factors=plan.common_factors,
                    scenario=ScenarioFactor(
                        scenario_id=planned.scenario_id,
                        scenario_version=planned.scenario_version,
                        scenario_instance_id=instance_id,
                        evidence_variant=planned.evidence_variant,
                        event_sequence_identity=DerivedIdentity.unavailable(_SEQUENCE_REASON),
                    ),
                    randomness=RandomnessFactor(
                        seed_policy=plan.seed_policy,
                        declared_seed_support=plan.declared_seed_support,
                        requested_seed=seed,
                    ),
                    configuration_specific=ConfigurationSpecific(
                        reasoning_input="normalized_evidence_sequence",
                        agent="b1-single-agent",
                        orchestration="single_agent",
                        prompt=plan.prompt,
                    ),
                    config_hash=DerivedIdentity.unavailable(_HASH_REASON),
                    shared_factors_fingerprint=DerivedIdentity.unavailable(_HASH_REASON),
                )
            )
    return tuple(configs)


_Config = ExperimentConfig | ExperimentConfigV2 | ExperimentConfigV3


class _InMemoryAttemptLog[AttemptT]:
    """Keeps every attempt in execution order, so a cancelled batch can still export.

    It also reserves each attempt's run and trace IDs before the attempt does any work
    (review of #87): a repeated ID would make the batch unexportable, so it is refused
    before the scenario runs or the provider is called. Run IDs name export
    directories, so they must also differ by more than letter case.
    """

    def __init__(self) -> None:
        self._attempts: list[AttemptT] = []
        self._run_ids: set[str] = set()
        self._trace_ids: set[str] = set()

    def reserve(self, run_id: str, trace_id: str) -> None:
        if run_id.casefold() in self._run_ids:
            raise DuplicateAttemptIdError(f"run ID {run_id!r} was already used in this batch")
        if trace_id in self._trace_ids:
            raise DuplicateAttemptIdError(f"trace ID {trace_id!r} was already used in this batch")
        self._run_ids.add(run_id.casefold())
        self._trace_ids.add(trace_id)

    def add(self, attempt: AttemptT) -> None:
        self._attempts.append(attempt)

    @property
    def attempts(self) -> tuple[AttemptT, ...]:
        return tuple(self._attempts)


class InMemoryAttemptLog(_InMemoryAttemptLog[AttemptResult]):
    """Exact legacy attempt log; reservation policy is shared with fresh v2 logs."""


@dataclass(frozen=True)
class BatchResult:
    plan: PilotBatchPlan
    configs: tuple[ExperimentConfig, ...]
    attempts: tuple[AttemptResult, ...]


async def run_b1_batch(
    plan: PilotBatchPlan,
    environment: AttemptEnvironment,
    log: InMemoryAttemptLog,
) -> BatchResult:
    """Run the frozen plan: one attempt per derived configuration, in order, retrying
    per its frozen retry policy.

    The configurations are derived here from the plan and the validated catalog, never
    taken from the caller, so every config ID, scenario instance and derived identity
    is the plan's (review of #87). A retry is a new attempt (new run_id) linked by
    `retry_of_run_id`; the original failure stays in the log (§4.6, §5.1). Runs are
    sequential, so no state is shared between concurrent attempts. Cancellation
    propagates after the attempt in flight is logged; `log` then still holds every
    finished attempt for export.

    `log` must be empty: it holds exactly this batch's attempts, so an earlier run's
    attempts are never returned or exported as part of this one.
    """
    if log.attempts:
        raise BatchPreflightError(
            f"the attempt log already holds {len(log.attempts)} attempts; use a new log per batch"
        )
    configs = derive_configs(plan, environment.catalog)
    preflight(plan, configs, environment)
    for config in configs:
        retry = config.common_factors.inference.retry
        attempt = await run_b1_attempt(config, environment, log)
        attempts = 1
        while attempt.record.failure_class in retry.retry_on and attempts < retry.max_attempts:
            attempt = await run_b1_attempt(
                config, environment, log, retry_of_run_id=attempt.record.run_id
            )
            attempts += 1
    return BatchResult(plan=plan, configs=configs, attempts=log.attempts)


def derive_configs(plan: PilotBatchPlan, catalog: ValidatedCatalog) -> tuple[ExperimentConfig, ...]:
    """`plan_configs`, with a plan the catalog cannot serve reported as a preflight error."""
    try:
        return plan_configs(plan, catalog)
    except (ValueError, ArtifactRejectedError) as exc:
        raise BatchPreflightError(f"the plan cannot be derived from the catalog: {exc}") from exc


def plan_matrix_problem(plan: PilotBatchPlan, configs: tuple[ExperimentConfig, ...]) -> str | None:
    return _plan_matrix_problem(plan, configs)


def _plan_matrix_problem(plan: PilotBatchPlan, configs: tuple[_Config, ...]) -> str | None:
    """The configurations must be exactly the plan's instance × repetition matrix (review
    of #87): one configuration per planned (scenario, version, variant, repetition) cell,
    for repetitions 1…`plan.repetitions`, under the plan's suite and batch. Completeness is
    judged against the frozen plan, not inferred from the configurations, so a tuple
    with a repetition removed from every instance is not mistaken for a smaller batch."""
    try:
        _planned_release_selections(plan)
    except ReleaseSelectionError as exc:
        return f"{exc.code}: planned instances select several revisions of {exc.detail['scenario_id']!r}"
    batches = sorted({(config.suite_id, config.batch_id) for config in configs})
    if batches != [(plan.suite_id, plan.batch_id)]:
        return f"the configurations cover {batches}, not the planned batch {plan.batch_id!r}"
    expected = set(_planned_cells(plan))
    cells = Counter(_cell(config) for config in configs)
    repeated = sorted(cell for cell, count in cells.items() if count > 1)
    if repeated:
        return f"instance × repetition cells planned more than once: {repeated}"
    unplanned = sorted(set(cells) - expected)
    if unplanned:
        return f"configurations outside the plan: {unplanned}"
    missing = sorted(expected - set(cells))
    if missing:
        return f"the instance × repetition matrix is incomplete; missing: {missing}"
    return None


def _derivation_problem(configs: tuple[_Config, ...], derived: tuple[_Config, ...]) -> str | None:
    """Each configuration must be exactly the one the plan and catalog derive for its
    cell (review of #87). This covers every field at once: the config ID, the
    catalog's scenario instance, the shared factors, the seed schedule and the derived
    identities, so a caller-supplied value cannot enter a RunRecord or an export."""
    by_cell = {_cell(config): config for config in derived}
    for config in configs:
        expected = by_cell[_cell(config)]  # the matrix check ran first: every cell is planned
        if config != expected:
            where = _first_difference(
                config.model_dump(mode="json"), expected.model_dump(mode="json")
            )
            return (
                f"{config.config_id}: {where} differs from the configuration the plan "
                "and catalog derive"
            )
    return None


Cell = tuple[str, str, str, int]


def _planned_cells(plan: PilotBatchPlan) -> list[Cell]:
    return [
        (planned.scenario_id, planned.scenario_version, planned.evidence_variant, repetition)
        for planned in plan.instances
        for repetition in range(1, plan.repetitions + 1)
    ]


def _cell(config: _Config) -> Cell:
    scenario = config.scenario
    return (
        scenario.scenario_id,
        scenario.scenario_version,
        scenario.evidence_variant,
        config.repetition_index,
    )


def _first_difference(actual: object, expected: object, path: str = "") -> str:
    """The dotted path of the first differing field, so the error says what drifted."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in expected:
            if actual.get(key) != expected[key]:
                return _first_difference(actual.get(key), expected[key], f"{path}.{key}")
    return path.lstrip(".") or "the configuration"


class BatchPreflightError(ValueError):
    """The batch cannot run as configured; nothing was executed."""


def preflight(
    plan: PilotBatchPlan,
    configs: tuple[ExperimentConfig, ...],
    environment: AttemptEnvironment,
) -> None:
    """Reject configurations that are not the plan's, or a batch the port would refuse on
    every attempt, before any attempt runs (review of #87): `build_manifest` would
    otherwise reject it only after provider calls were made.

    `run_b1_batch` passes the configurations it derived; a caller checking a stored
    tuple (for a rerun) gets the same checks. Building a port has no side effects; it
    is discarded after reading its settings.
    """
    if not configs:
        raise BatchPreflightError("a batch needs at least one configuration")
    batches = sorted({(config.suite_id, config.batch_id) for config in configs})
    if len(batches) != 1:
        raise BatchPreflightError(f"one run covers one suite and batch, got {batches}")
    counts = Counter(config.config_id for config in configs)
    repeated = sorted(config_id for config_id, count in counts.items() if count > 1)
    if repeated:
        raise BatchPreflightError(f"config IDs are not unique: {repeated}")
    problem = plan_matrix_problem(plan, configs) or _derivation_problem(
        configs, derive_configs(plan, environment.catalog)
    )
    if problem is not None:
        raise BatchPreflightError(problem)
    port = environment.port_factory(InMemoryCallRecorder())
    for config in configs:
        _check_environment(config, environment, port)


def _check_environment(
    config: _Config, environment: AttemptEnvironment, port: InferencePort
) -> None:
    if config.configuration_specific.prompt != environment.prompt.prompt:
        raise BatchPreflightError(
            f"{config.config_id}: the B1 prompt does not match the frozen configuration"
        )
    factors = config.common_factors
    if factors.model.provider != port.provider:
        raise BatchPreflightError(
            f"{config.config_id}: provider {factors.model.provider!r} "
            f"does not match the adapter {port.provider!r}"
        )
    if factors.inference.limits != port.limits:
        raise BatchPreflightError(
            f"{config.config_id}: the port limits differ from the frozen configuration"
        )
    if factors.inference.timeout_ms > port.limits.max_timeout_ms:
        raise BatchPreflightError(
            f"{config.config_id}: timeout_ms exceeds the port ceiling {port.limits.max_timeout_ms}"
        )
