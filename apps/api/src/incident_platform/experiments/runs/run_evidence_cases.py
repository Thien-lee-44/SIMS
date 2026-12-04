"""Check planned inputs before running the B1 case."""

from dataclasses import dataclass, replace
from datetime import datetime

from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_RECORD_KIND,
    EVIDENCE_RUN_SETTINGS_KIND,
    EvidenceRunRecord,
    EvidenceRunSettings,
    dump_evidence_run_record,
    dump_evidence_run_settings,
    parse_evidence_run_record,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    _copy_checked_scenario,
    verify_experiment_identities,
)
from incident_platform.experiments.runs.evidence_attempt import (
    AttemptArtifacts,
    AttemptEnvironment,
    _attempt_artifacts,
    _Outcome,
    _Progress,
    _record_fields,
    _run_attempt,
)
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    PlannedInstance,
    _check_environment,
    _config_id,
    _find_settings_mismatch,
    _InMemoryAttemptLog,
    _plan_matrix_problem,
)
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    _copy_checked_evidence_plan,
    build_evidence_run_settings,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.storage.batch_export import _check_attempt, _RetryLineage
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    TraceRecord,
)
from incident_platform.inference.model import InferenceResult, RunContext
from incident_platform.inference.port import InMemoryCallRecorder
from incident_platform.scenario.catalog import ValidatedCatalog, select_scenario_inputs
from incident_platform.scenario.loader import parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import ScenarioRunRecord, _run_prepared_scenario
from incident_platform.scenario.scheduler import EvidenceSender, ReplayConfig
from incident_platform.scenario.variants import generate_variant


@dataclass(frozen=True)
class CheckedEvidenceAttempt:
    record: EvidenceRunRecord
    artifacts: AttemptArtifacts
    planned_scenario: ScenarioDefinition


class EvidenceAttemptLog(_InMemoryAttemptLog[CheckedEvidenceAttempt]):
    """New runs and reserved IDs for an evidence batch."""


@dataclass(frozen=True)
class CheckedEvidenceBatch:
    plan: EvidenceRunPlan
    configs: tuple[EvidenceRunSettings, ...]
    attempts: tuple[CheckedEvidenceAttempt, ...]


@dataclass(frozen=True)
class _LoadedScenarioSource:
    """Copy of a source file and its path in the case catalog."""

    scenario: ScenarioDefinition
    path: str


def _planned_source(config: EvidenceRunSettings, catalog: ValidatedCatalog) -> _LoadedScenarioSource:
    scenario = config.scenario
    (seed,) = select_scenario_inputs(catalog, ((scenario.scenario_id, scenario.scenario_input_id),))
    base = copy_scenario_base(seed.base)
    instance = generate_variant(base, scenario.evidence_variant).instance
    checked = parse_scenario(copy_model_fields(instance, SCENARIO_SCHEMA_ID, ScenarioDefinition))
    return _LoadedScenarioSource(checked, seed.path)


def _prepare(
    config: EvidenceRunSettings, environment: AttemptEnvironment
) -> tuple[EvidenceRunSettings, _LoadedScenarioSource, AttemptEnvironment]:
    checked = parse_evidence_run_settings(dump_evidence_run_settings(config))
    planned = PlannedInstance(
        scenario_id=checked.scenario.scenario_id,
        scenario_input_id=checked.scenario.scenario_input_id,
        evidence_variant=checked.scenario.evidence_variant,
    )
    if checked.config_id != _config_id(planned, checked.repetition_index):
        raise BatchPreflightError("the settings ID does not match the planned case")
    source = _planned_source(checked, environment.catalog)
    verified = verify_experiment_identities(
        checked, source.scenario, replay_origin=environment.replay_origin
    )
    prompt = B1Prompt.model_validate(
        copy_model_fields(environment.prompt, EVIDENCE_RUN_SETTINGS_KIND, B1Prompt)
    )
    checked_environment = replace(
        environment, prompt=prompt, replay_origin=datetime.fromisoformat(verified.replay_origin)
    )
    _check_environment(checked, checked_environment, checked_environment.port_factory(InMemoryCallRecorder()))
    return checked, source, checked_environment


def check_evidence_batch(
    plan: EvidenceRunPlan,
    configs: tuple[EvidenceRunSettings, ...],
    environment: AttemptEnvironment,
) -> None:
    """Verify the complete matrix, full sources and actual origin before any attempt."""
    checked_plan = _copy_checked_evidence_plan(plan)
    checked = tuple(parse_evidence_run_settings(dump_evidence_run_settings(c)) for c in configs)
    expected = build_evidence_run_settings(checked_plan, environment.catalog)
    problem = _plan_matrix_problem(checked_plan, checked)
    if problem is None:
        problem = _find_settings_mismatch(checked, expected)
    if problem is not None:
        raise BatchPreflightError(problem)
    for config in checked:
        _prepare(config, environment)


def _retry_preflight(
    config: EvidenceRunSettings,
    source: ScenarioDefinition,
    environment: AttemptEnvironment,
    log: EvidenceAttemptLog,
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
        checked_record = parse_evidence_run_record(dump_evidence_run_record(previous.record))
        _check_attempt(checked_record, previous.artifacts, {config.config_id: config})
        previous_source = _copy_checked_scenario(previous.planned_scenario)
        verify_experiment_identities(
            config, previous_source, replay_origin=environment.replay_origin
        )
        if previous_source.model_dump(mode="json", exclude_unset=True) != source.model_dump(
            mode="json", exclude_unset=True
        ):
            raise BatchPreflightError("the source copy changed before retry")
        trace = TraceRecord(
            schema_id=ACTION_TRACE_KIND,
            run_id=checked_record.run_id,
            trace_id=checked_record.trace_id,
            incident_id=checked_record.incident_id,
            scenario_run=previous.artifacts.scenario_run,
            reasoning_input=previous.artifacts.reasoning_input,
            calls=previous.artifacts.trace,
        )
        lineage.add(checked_record, trace, config)
    parent = parse_evidence_run_record(dump_evidence_run_record(prior[-1].record))
    policy = config.common_factors.inference.retry
    if (
        (parent.suite_id, parent.batch_id, parent.config_hash, parent.comparison_inputs_hash)
        != (config.suite_id, config.batch_id, config.config_hash, config.comparison_inputs_hash)
        or parent.failure_class not in policy.retry_on
        or len(prior) >= policy.max_attempts
    ):
        raise BatchPreflightError("retry differs from its saved configuration or retry policy")
    for previous in prior:
        request = previous.artifacts.reasoning_input
        if request is not None and request.messages[0].content != environment.prompt.system_text:
            raise BatchPreflightError("retry prompt text differs from its saved reasoning input")


async def run_checked_evidence_attempt(
    config: EvidenceRunSettings,
    environment: AttemptEnvironment,
    log: EvidenceAttemptLog,
    *,
    retry_of_run_id: str | None = None,
) -> CheckedEvidenceAttempt:
    """Check the inputs again before starting. Save the outcome of each attempt."""
    checked, source, checked_environment = _prepare(config, environment)
    _retry_preflight(checked, source.scenario, checked_environment, log, retry_of_run_id)
    scenario = source.scenario
    loaded = LoadedScenario(
        ScenarioRunContext(
            scenario.scenario_id,
            scenario.scenario_input_id,
            scenario.scenario_instance_id,
            scenario.evidence_variant,
            source.path,
        ),
        scenario.events,
    )

    async def execute(sender: EvidenceSender, context: RunContext) -> ScenarioRunRecord:
        return await _run_prepared_scenario(
            loaded,
            sender,
            ReplayConfig(checked_environment.replay_origin, "unpaced"),
            clock=checked_environment.clock,
            monotonic=checked_environment.monotonic,
            new_run_id=lambda: context.run_id,
        )

    def build(
        context: RunContext,
        progress: _Progress,
        trace: tuple[InferenceResult, ...],
        outcome: _Outcome,
    ) -> CheckedEvidenceAttempt:
        fields = _record_fields(checked, context, progress, trace, outcome)
        record = EvidenceRunRecord.model_validate({"schema_id": EVIDENCE_RUN_RECORD_KIND, **fields})
        return CheckedEvidenceAttempt(record, _attempt_artifacts(progress, trace), scenario)

    return await _run_attempt(
        checked,
        checked_environment,
        log.reserve,
        log.add,
        build,
        retry_of_run_id=retry_of_run_id,
        scenario_execution=execute,
    )


async def run_checked_evidence_batch(
    plan: EvidenceRunPlan, environment: AttemptEnvironment, log: EvidenceAttemptLog
) -> CheckedEvidenceBatch:
    if log.attempts:
        raise BatchPreflightError("start each batch with an empty attempt log")
    checked = _copy_checked_evidence_plan(plan)
    configs = build_evidence_run_settings(checked, environment.catalog)
    check_evidence_batch(checked, configs, environment)
    for config in configs:
        policy = config.common_factors.inference.retry
        attempt = await run_checked_evidence_attempt(config, environment, log)
        count = 1
        while attempt.record.failure_class in policy.retry_on and count < policy.max_attempts:
            attempt = await run_checked_evidence_attempt(
                config, environment, log, retry_of_run_id=attempt.record.run_id
            )
            count += 1
    return CheckedEvidenceBatch(checked, configs, log.attempts)
