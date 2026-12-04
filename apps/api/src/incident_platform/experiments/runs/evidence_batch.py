"""Plan B1 cases and run them with the configured retry rules."""

from collections import Counter
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import MAX_STABLE_ID_LENGTH, StableId
from incident_platform.experiments.inputs.evidence_run_records import EvidenceRunSettings
from incident_platform.experiments.runs.evidence_attempt import (
    AttemptEnvironment,
    DuplicateAttemptIdError,
)
from incident_platform.experiments.storage.paired_records import RawAndStateRunSettings
from incident_platform.experiments.storage.run_records import (
    CommonFactors,
    DeclaredSeedSupport,
    path_safe_id,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.inference.port import InferencePort
from incident_platform.scenario.catalog import (
    SCENARIO_SELECTED_TWICE,
    ScenarioInputSelectionError,
)
from incident_platform.scenario.model import EvidenceVariant


class _RunData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class PlannedInstance(_RunData):
    scenario_id: StableId
    scenario_input_id: StableId
    evidence_variant: EvidenceVariant


class EvidenceBatchPlan(_RunData):
    """Plan the cases and seeds for one evidence check."""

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
    The hash of the original ID gives a shorter ID that can be saved."""
    readable = (
        f"{planned.scenario_id}.{planned.scenario_input_id}"
        f".{planned.evidence_variant}.rep{repetition}"
    )
    if len(readable) > MAX_STABLE_ID_LENGTH:
        return f"cfg-{hash_bytes(readable.encode())[:40]}"
    return path_safe_id(readable)


def _planned_scenario_inputs(plan: EvidenceBatchPlan) -> tuple[tuple[str, str], ...]:
    """All conditions for a scenario use the input set chosen for the plan."""
    selected: dict[str, str] = {}
    for planned in plan.instances:
        previous = selected.get(planned.scenario_id)
        if previous is not None and previous != planned.scenario_input_id:
            raise ScenarioInputSelectionError(
                SCENARIO_SELECTED_TWICE,
                {
                    "scenario_id": planned.scenario_id,
                    "scenario_input_ids": sorted((previous, planned.scenario_input_id)),
                },
            )
        selected[planned.scenario_id] = planned.scenario_input_id
    return tuple(selected.items())


_Config = EvidenceRunSettings | RawAndStateRunSettings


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


def _plan_matrix_problem(plan: EvidenceBatchPlan, configs: tuple[_Config, ...]) -> str | None:
    """The configurations must be exactly the plan's instance × repetition matrix (review
    of #87): one configuration per planned (scenario, version, variant, repetition) cell,
    for repetitions 1…`plan.repetitions`, under the plan's suite and batch. Completeness is
    judged against the saved plan, not inferred from the configurations, so a tuple
    with a repetition removed from every instance is not mistaken for a smaller batch."""
    try:
        _planned_scenario_inputs(plan)
    except ScenarioInputSelectionError as exc:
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


def _find_settings_mismatch(configs: tuple[_Config, ...], expected: tuple[_Config, ...]) -> str | None:
    """Each configuration must match the settings built from the plan and catalog for its
    cell (review of #87). This covers every field at once: the config ID, the
    catalog's scenario instance, the shared factors, the seed schedule and the expected
    identities, so a caller-supplied value cannot enter a RunRecord or an export."""
    by_cell = {_cell(config): config for config in expected}
    for config in configs:
        planned_config = by_cell[_cell(config)]
        if config != planned_config:
            where = _first_difference(
                config.model_dump(mode="json"), planned_config.model_dump(mode="json")
            )
            return (
                f"{config.config_id}: {where} differs from the configuration the plan "
                "and catalog provide"
            )
    return None


Cell = tuple[str, str, str, int]


def _planned_cells(plan: EvidenceBatchPlan) -> list[Cell]:
    return [
        (planned.scenario_id, planned.scenario_input_id, planned.evidence_variant, repetition)
        for planned in plan.instances
        for repetition in range(1, plan.repetitions + 1)
    ]


def _cell(config: _Config) -> Cell:
    scenario = config.scenario
    return (
        scenario.scenario_id,
        scenario.scenario_input_id,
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


def _check_environment(
    config: _Config, environment: AttemptEnvironment, port: InferencePort
) -> None:
    if config.configuration_specific.prompt != environment.prompt.prompt:
        raise BatchPreflightError(
            f"{config.config_id}: the B1 prompt does not match the saved configuration"
        )
    factors = config.common_factors
    if factors.model.provider != port.provider:
        raise BatchPreflightError(
            f"{config.config_id}: provider {factors.model.provider!r} "
            f"does not match the adapter {port.provider!r}"
        )
    if factors.inference.limits != port.limits:
        raise BatchPreflightError(
            f"{config.config_id}: the port limits differ from the saved configuration"
        )
    if factors.inference.timeout_ms > port.limits.max_timeout_ms:
        raise BatchPreflightError(
            f"{config.config_id}: timeout_ms exceeds the port ceiling {port.limits.max_timeout_ms}"
        )
