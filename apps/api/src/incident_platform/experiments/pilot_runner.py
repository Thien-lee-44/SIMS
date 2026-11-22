"""Fresh B1 v2 execution: verified planned inputs before any attempt effects.

The completion-only B1 trace remains v1; this is not general action-trace capture
or a controlled-comparability assertion for unresolved DEV-pilot factors.
"""

from dataclasses import dataclass, replace
from datetime import datetime

from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.batch import (
    BatchPreflightError,
    PlannedInstance,
    _check_environment,
    _config_id,
    _derivation_problem,
    _InMemoryAttemptLog,
    _plan_matrix_problem,
)
from incident_platform.experiments.export import _check_attempt, _RetryLineage
from incident_platform.experiments.identities import (
    _scenario_snapshot,
    verify_experiment_identities,
)
from incident_platform.experiments.pilot_batch import (
    PilotBatchPlanV2,
    _plan_snapshot,
    plan_configs_v2,
)
from incident_platform.experiments.pilot_records import (
    V2_RECORD_SCHEMA_VERSION,
    ExperimentConfigV2,
    RunRecordV2,
    dump_experiment_config_v2,
    dump_run_record_v2,
    parse_experiment_config_v2,
    parse_run_record_v2,
)
from incident_platform.experiments.records import (
    RECORD_SCHEMA_VERSION,
    TRACE_RECORD_SCHEMA_ID,
    TraceRecord,
)
from incident_platform.experiments.runner import (
    AttemptArtifacts,
    AttemptEnvironment,
    _attempt_artifacts,
    _Outcome,
    _Progress,
    _record_fields,
    _run_attempt,
)
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.inference.model import InferenceResult, RunContext
from incident_platform.inference.port import InMemoryCallRecorder
from incident_platform.scenario.catalog import ValidatedCatalog, select_catalog_release
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import ScenarioRunRecord, _run_prepared_scenario
from incident_platform.scenario.scheduler import EvidenceSink, ReplayConfig
from incident_platform.scenario.variants import generate_variant


@dataclass(frozen=True)
class AttemptResultV2:
    record: RunRecordV2
    artifacts: AttemptArtifacts
    planned_scenario: ScenarioDefinition


class InMemoryAttemptLogV2(_InMemoryAttemptLog[AttemptResultV2]):
    """A fresh v2 batch's attempts and shared collision-safe ID reservations."""


@dataclass(frozen=True)
class BatchResultV2:
    plan: PilotBatchPlanV2
    configs: tuple[ExperimentConfigV2, ...]
    attempts: tuple[AttemptResultV2, ...]


@dataclass(frozen=True)
class _LoadedScenarioSource:
    """Private source snapshot with its existing catalog-relative audit path."""

    scenario: ScenarioDefinition
    path: str


def _planned_source(config: ExperimentConfigV2, catalog: ValidatedCatalog) -> _LoadedScenarioSource:
    scenario = config.scenario
    (seed,) = select_catalog_release(catalog, ((scenario.scenario_id, scenario.scenario_version),))
    base = snapshot_scenario_base(seed.base)
    instance = generate_variant(base, scenario.evidence_variant).instance
    checked = parse_scenario(detached_model(instance, SCENARIO_SCHEMA_ID, ScenarioDefinition))
    return _LoadedScenarioSource(checked, seed.path)


def _prepare(
    config: ExperimentConfigV2, environment: AttemptEnvironment
) -> tuple[ExperimentConfigV2, _LoadedScenarioSource, AttemptEnvironment]:
    checked = parse_experiment_config_v2(dump_experiment_config_v2(config))
    planned = PlannedInstance(
        scenario_id=checked.scenario.scenario_id,
        scenario_version=checked.scenario.scenario_version,
        evidence_variant=checked.scenario.evidence_variant,
    )
    if checked.config_id != _config_id(planned, checked.repetition_index):
        raise BatchPreflightError("v2 config ID differs from its planned cell")
    source = _planned_source(checked, environment.catalog)
    verified = verify_experiment_identities(
        checked, source.scenario, replay_origin=environment.replay_origin
    )
    prompt = B1Prompt.model_validate(
        detached_model(environment.prompt, "experiment_config", B1Prompt)
    )
    frozen = replace(
        environment, prompt=prompt, replay_origin=datetime.fromisoformat(verified.replay_origin)
    )
    _check_environment(checked, frozen, frozen.port_factory(InMemoryCallRecorder()))
    return checked, source, frozen


def preflight_v2(
    plan: PilotBatchPlanV2,
    configs: tuple[ExperimentConfigV2, ...],
    environment: AttemptEnvironment,
) -> None:
    """Verify the complete matrix, full sources and actual origin before any attempt."""
    checked_plan = _plan_snapshot(plan)
    checked = tuple(parse_experiment_config_v2(dump_experiment_config_v2(c)) for c in configs)
    expected = plan_configs_v2(checked_plan, environment.catalog)
    problem = _plan_matrix_problem(checked_plan, checked)
    if problem is None:
        problem = _derivation_problem(checked, expected)
    if problem is not None:
        raise BatchPreflightError(problem)
    for config in checked:
        _prepare(config, environment)


def _retry_preflight(
    config: ExperimentConfigV2,
    source: ScenarioDefinition,
    environment: AttemptEnvironment,
    log: InMemoryAttemptLogV2,
    retry_of_run_id: str | None,
) -> None:
    prior = [a for a in log.attempts if a.record.config_id == config.config_id]
    if retry_of_run_id is None:
        if prior:
            raise BatchPreflightError("the configuration already has an original attempt")
        return
    if not prior or prior[-1].record.run_id != retry_of_run_id:
        raise BatchPreflightError("retry must reference this configuration's latest logged attempt")
    lineage = _RetryLineage()
    for previous in prior:
        checked_record = parse_run_record_v2(dump_run_record_v2(previous.record))
        _check_attempt(checked_record, previous.artifacts, {config.config_id: config})
        previous_source = _scenario_snapshot(previous.planned_scenario)
        verify_experiment_identities(
            config, previous_source, replay_origin=environment.replay_origin
        )
        if previous_source.model_dump(mode="json", exclude_unset=True) != source.model_dump(
            mode="json", exclude_unset=True
        ):
            raise BatchPreflightError("retry changed the retained frozen source snapshot")
        trace = TraceRecord(
            schema_id=TRACE_RECORD_SCHEMA_ID,
            schema_version=RECORD_SCHEMA_VERSION,
            run_id=checked_record.run_id,
            trace_id=checked_record.trace_id,
            incident_id=checked_record.incident_id,
            scenario_run=previous.artifacts.scenario_run,
            reasoning_input=previous.artifacts.reasoning_input,
            calls=previous.artifacts.trace,
        )
        lineage.add(checked_record, trace, config)
    parent = parse_run_record_v2(dump_run_record_v2(prior[-1].record))
    policy = config.common_factors.inference.retry
    if (
        (parent.suite_id, parent.batch_id, parent.config_hash, parent.shared_factors_fingerprint)
        != (config.suite_id, config.batch_id, config.config_hash, config.shared_factors_fingerprint)
        or parent.failure_class not in policy.retry_on
        or len(prior) >= policy.max_attempts
    ):
        raise BatchPreflightError("retry differs from its frozen configuration or retry policy")
    for previous in prior:
        request = previous.artifacts.reasoning_input
        if request is not None and request.messages[0].content != environment.prompt.system_text:
            raise BatchPreflightError("retry prompt text differs from its retained reasoning input")


async def run_b1_attempt_v2(
    config: ExperimentConfigV2,
    environment: AttemptEnvironment,
    log: InMemoryAttemptLogV2,
    *,
    retry_of_run_id: str | None = None,
) -> AttemptResultV2:
    """Start only after recomputation; preserve every started attempt's observed outcome."""
    checked, source, frozen = _prepare(config, environment)
    _retry_preflight(checked, source.scenario, frozen, log, retry_of_run_id)
    scenario = source.scenario
    loaded = LoadedScenario(
        ScenarioRunContext(
            scenario.scenario_id,
            scenario.scenario_version,
            scenario.scenario_instance_id,
            scenario.evidence_variant,
            source.path,
        ),
        scenario.events,
    )

    async def execute(sink: EvidenceSink, context: RunContext) -> ScenarioRunRecord:
        return await _run_prepared_scenario(
            loaded,
            sink,
            ReplayConfig(frozen.replay_origin, "unpaced"),
            clock=frozen.clock,
            monotonic=frozen.monotonic,
            new_run_id=lambda: context.run_id,
        )

    def build(
        context: RunContext,
        progress: _Progress,
        trace: tuple[InferenceResult, ...],
        outcome: _Outcome,
    ) -> AttemptResultV2:
        record = RunRecordV2.model_validate(
            _record_fields(
                checked, context, progress, trace, outcome, schema_version=V2_RECORD_SCHEMA_VERSION
            )
        )
        return AttemptResultV2(record, _attempt_artifacts(progress, trace), scenario)

    return await _run_attempt(
        checked,
        frozen,
        log.reserve,
        log.add,
        build,
        retry_of_run_id=retry_of_run_id,
        scenario_execution=execute,
    )


async def run_b1_batch_v2(
    plan: PilotBatchPlanV2, environment: AttemptEnvironment, log: InMemoryAttemptLogV2
) -> BatchResultV2:
    if log.attempts:
        raise BatchPreflightError("use a new empty attempt log for each v2 batch")
    checked = _plan_snapshot(plan)
    configs = plan_configs_v2(checked, environment.catalog)
    preflight_v2(checked, configs, environment)
    for config in configs:
        policy = config.common_factors.inference.retry
        attempt = await run_b1_attempt_v2(config, environment, log)
        count = 1
        while attempt.record.failure_class in policy.retry_on and count < policy.max_attempts:
            attempt = await run_b1_attempt_v2(
                config, environment, log, retry_of_run_id=attempt.record.run_id
            )
            count += 1
    return BatchResultV2(checked, configs, log.attempts)
