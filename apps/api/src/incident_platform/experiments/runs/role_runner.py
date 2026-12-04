"""B3 strategy over the common attempt lifecycle and actual scenario ingestion."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from incident_platform.agents.checked_role_workflow import build_checked_role_workflow
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import (
    WORKFLOW_COMPLETED,
    FixedWorkflow,
    FixedWorkflowResult,
    WorkflowTools,
)
from incident_platform.common.content_hash import saved_content_hasher
from incident_platform.contracts.baselines import B3
from incident_platform.contracts.experiment_hashes import (
    FiveRoleConfigHash,
    FiveRoleSharedSettingsHash,
)
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.digital_twin.context_interfaces import SavedContextSources
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.experiments.inputs.input_hashes import (
    _copy_checked_scenario,
    check_and_encode_hash_input,
)
from incident_platform.experiments.inputs.role_hashes import check_five_role_hashes
from incident_platform.experiments.inputs.role_settings import (
    FiveRoleRunSettings,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.runs.evidence_attempt import (
    INGESTION_REJECTED_EVENTS,
    Clock,
    IdSource,
    Monotonic,
    PortFactory,
    _Finish,
    _Outcome,
    _Progress,
    _rejected_deliveries,
    _scenario_artifact,
    _scenario_failure,
    _utc_text,
    run_attempt_lifecycle,
)
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    _InMemoryAttemptLog,
)
from incident_platform.experiments.sources.role_sources import (
    ContextReaderWithLog,
    EvaluationReaderWithLog,
    SourceReaderWithLog,
    SourceReadRecorder,
    record_tool_source_reads,
)
from incident_platform.experiments.storage.role_records import (
    ROLE_RUN,
    ROLE_RUN_DETAILS,
    FiveRoleRunRecord,
    RoleExecutionRecord,
    role_usage,
)
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
)
from incident_platform.inference.model import (
    CALL_PROVIDER_ERROR,
    CALL_TIMED_OUT,
    InferenceResult,
    RunContext,
)
from incident_platform.inference.port import InMemoryCallRecorder
from incident_platform.output.acceptance_record import acceptance_record
from incident_platform.output.full_acceptance import FullAttemptAcceptance
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import ExecutionCounts
from incident_platform.scenario.catalog import ValidatedCatalog, select_scenario_inputs
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.sop.source_interfaces import SopEvaluationReader, SopSourceReader
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.evidence_session import (
    STATE_BUILDER_ID,
    EvidenceStateHistory,
    EvidenceStateSession,
)
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import FiveRoleSettingsReference, FiveRoleTrace
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class RoleRuntimeResources:
    source_reader: SopSourceReader
    evaluation_reader: SopEvaluationReader
    context_service: ContextService | None
    tools: WorkflowTools
    output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext]
    dt_sources: SavedContextSources | None = None


ResourceFactory = Callable[[RunContext, EvidenceStateHistory], RoleRuntimeResources]


@dataclass(frozen=True)
class RoleAttemptEnvironment:
    catalog: ValidatedCatalog
    port_factory: PortFactory
    resources: ResourceFactory
    replay_origin: datetime
    new_id: IdSource
    clock: Clock
    monotonic: Monotonic


@dataclass(frozen=True)
class RoleAttemptResult:
    record: FiveRoleRunRecord
    execution: RoleExecutionRecord
    planned_scenario: ScenarioDefinition
    action_trace: FiveRoleTrace
    ingestion_trace: FiveRoleTrace


class InMemoryRoleAttemptLog(_InMemoryAttemptLog[RoleAttemptResult]):
    """Existing collision-safe reservation lifecycle, with exact role observations."""


class _WorkflowObservation:
    def __init__(self) -> None:
        self.result: FixedWorkflowResult | None = None

    def record(self, result: FixedWorkflowResult) -> None:
        if self.result is not None:
            raise RuntimeError("workflow observation already saved")
        self.result = result


def role_incident_id(config: FiveRoleRunSettings) -> str:
    digest = saved_content_hasher.start(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode())
    return "inc-" + digest.hexdigest()[:24]


def role_source(config: FiveRoleRunSettings, environment: RoleAttemptEnvironment) -> ScenarioDefinition:
    scenario = config.scenario
    (seed,) = select_scenario_inputs(environment.catalog, ((scenario.scenario_id, scenario.scenario_input_id),))
    source = _copy_checked_scenario(generate_variant(copy_scenario_base(seed.base), scenario.evidence_variant).instance)
    check_five_role_hashes(config, source, replay_origin=environment.replay_origin)
    return source


def role_trace(config: FiveRoleRunSettings, context: RunContext, environment: RoleAttemptEnvironment,
               retry_of_run_id: str | None) -> TraceSession:
    specific = config.configuration_specific
    assert isinstance(specific, RoleConfigurationSpecific)
    assert isinstance(config.config_hash, FiveRoleConfigHash)
    return TraceSession(FiveRoleTrace(
        schema_id="role_run_trace", run_id=context.run_id,
        trace_id=context.trace_id, incident_id=context.incident_id,
        config=FiveRoleSettingsReference(config_id=config.config_id, config_hash=config.config_hash),
        retry_of_run_id=retry_of_run_id, trace_status="open",
        limits=specific.resources.trace_limits, events=(),
    ), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)


async def run_role_attempt(
    config: FiveRoleRunSettings, environment: RoleAttemptEnvironment, log: InMemoryRoleAttemptLog,
    *, retry_of_run_id: str | None = None,
) -> RoleAttemptResult:
    checked = FiveRoleRunSettings.model_validate(config)
    specific = checked.configuration_specific
    if checked.configuration != B3 or not isinstance(specific, RoleConfigurationSpecific):
        raise BatchPreflightError("the role adapter requires a fixed B3 plan")
    source = role_source(checked, environment)
    prior = [a for a in log.attempts if a.record.config_id == checked.config_id]
    retry = checked.common_factors.inference.retry
    if prior:
        if (retry_of_run_id != prior[-1].record.run_id or len(prior) >= retry.max_attempts
            or prior[-1].record.failure_class not in retry.retry_on
            or any(a.record.config_hash != checked.config_hash
                   or check_and_encode_hash_input(a.planned_scenario.model_dump(mode="json", exclude_unset=True))
                   != check_and_encode_hash_input(source.model_dump(mode="json", exclude_unset=True))
                   for a in prior)):
            raise BatchPreflightError("retry differs from saved checked attempt or retry limits")
    elif retry_of_run_id is not None:
        raise BatchPreflightError("retry parent is unavailable")
    probe = environment.port_factory(InMemoryCallRecorder())
    common = checked.common_factors
    if (probe.provider != common.model.provider or probe.limits != common.inference.limits
        or common.inference.timeout_ms > probe.limits.max_timeout_ms):
        raise BatchPreflightError("role port differs from checked provider/limits")
    builder: EvidenceStateSession
    trace: TraceSession
    ingestion_trace: TraceSession
    workflow: FixedWorkflow | None = None
    observation = _WorkflowObservation()
    contexts: list[FullOutputContext] = []
    read_recorder = SourceReadRecorder([])

    def prepare(context: RunContext) -> None:
        nonlocal builder, trace, ingestion_trace
        trace = role_trace(checked, context, environment, retry_of_run_id)
        ingestion_scope = context.model_copy(update={"trace_id": environment.new_id()})
        if ingestion_scope.trace_id == context.trace_id:
            raise ValueError("ingestion trace must have a distinct identity")
        ingestion_trace = role_trace(checked, ingestion_scope, environment, retry_of_run_id)
        initial = specific.initial_state_declarations.build(
            run_id=context.run_id, incident_id=context.incident_id,
        )
        builder = EvidenceStateSession(initial, actor=DeltaActor(
            kind="service", actor_id=STATE_BUILDER_ID, role=None,
        ), new_delta_id=environment.new_id, created_at=lambda: _utc_text(environment.clock()),
            trace=ingestion_trace)

    async def execute(context: RunContext, recorder: InMemoryCallRecorder, progress: _Progress,
                      finish: _Finish[RoleAttemptResult]) -> RoleAttemptResult:
        nonlocal workflow
        builder.begin_scenario()
        seed = environment.catalog.find(source.scenario_id, source.scenario_input_id)
        assert seed is not None
        loaded = LoadedScenario(ScenarioRunContext(
            source.scenario_id, source.scenario_input_id, source.scenario_instance_id,
            source.evidence_variant, seed.path,
        ), source.events)
        progress.scenario = await _run_prepared_scenario(
            loaded, builder, ReplayConfig(environment.replay_origin, "unpaced"),
            clock=environment.clock, monotonic=environment.monotonic,
            new_run_id=lambda: context.run_id,
        )
        if progress.scenario.execution_status != REPLAY_COMPLETED:
            return finish(RUN_FAILED, ("scenario_failed", _scenario_failure(progress.scenario)))
        rejected = _rejected_deliveries(progress.scenario)
        if rejected:
            return finish(RUN_FAILED, ("scenario_failed", {"code": INGESTION_REJECTED_EVENTS, "events": rejected}))
        history = builder.history
        resources = environment.resources(context, history)
        reader = SourceReaderWithLog(resources.source_reader, context.run_id, history.stored_evidence_records, read_recorder)
        resources = replace(resources, source_reader=reader,
            evaluation_reader=EvaluationReaderWithLog(resources.evaluation_reader, read_recorder),
            context_service=ContextReaderWithLog(resources.context_service, resources.dt_sources, read_recorder)
            if resources.context_service is not None else None,
            tools=replace(resources.tools, registry=record_tool_source_reads(
                resources.tools.registry, reader, resources.dt_sources, read_recorder,
            )))
        session = RoleStateSession(history.current_state, {
            (context.run_id, record.evidence_id): record for record in history.stored_evidence_records
        }, source_reader=resources.source_reader, evaluation_reader=resources.evaluation_reader,
            context_service=resources.context_service,
            source_material_policy=specific.resources.source_material_policy)

        def output_context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
            selected = FullOutputContext.model_validate(resources.output_context(state, counts))
            available = {(context.run_id, record.evidence_id, record.schema_id)
                         for record in history.stored_evidence_records}
            if (selected.run_id, selected.incident_id) != (context.run_id, context.incident_id) or any(
                (ref.run_id, ref.evidence_id, ref.schema_id) not in available
                for ref in selected.evidence_sources
            ):
                raise ValueError("output context cites evidence outside accepted ingestion")
            contexts.append(selected)
            return selected

        workflow = build_checked_role_workflow(
            checked, source, replay_origin=environment.replay_origin, state_session=session,
            port=environment.port_factory(recorder), trace=trace, tools=resources.tools,
            output_context=output_context, new_call_id=environment.new_id, recorder=observation,
        )
        progress.stage = "inference"
        result = await workflow.run()
        if result.status != WORKFLOW_COMPLETED or result.acceptance is None:
            calls = recorder.results
            if calls and calls[-1].status == CALL_TIMED_OUT:
                return finish(RUN_TIMED_OUT, (RUN_FAILURE_TIMEOUT, {"stage": "roles"}))
            if calls and calls[-1].status == CALL_PROVIDER_ERROR:
                return finish(RUN_FAILED, ("provider_error", {"stage": "roles"}))
            return finish(RUN_FAILED, ("runner_error", {"stage": "roles"}))
        outcome = result.acceptance.outcome
        finish_outcome = {ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION, INFORMATION_REQUIRED: INFORMATION_REQUIRED,
                    HUMAN_HANDOFF: HUMAN_HANDOFF}.get(outcome)
        if finish_outcome is None:
            return finish(RUN_FAILED, ("invalid_output", {"stage": "acceptance"}))
        return finish(RUN_COMPLETED, None, finish_outcome)

    def build(context: RunContext, progress: _Progress, calls: tuple[InferenceResult, ...],
              outcome: _Outcome) -> RoleAttemptResult:
        ingestion = builder.history
        observed = observation.result
        history = observed.history if observed is not None else (
            workflow.executor.state_session.history if workflow is not None else None
        )
        state = history.current_state if history is not None else ingestion.current_state
        acceptance = None
        if observed is not None and observed.acceptance is not None:
            selected = workflow.executor.acceptance_context if workflow is not None else None
            if selected is None:
                raise ValueError("acceptance lacks its actual context")
            acceptance = acceptance_record(context.run_id, context.incident_id, FullAttemptAcceptance(
                common.acceptance, selected, observed.acceptance,
            ))
        execution = RoleExecutionRecord.model_validate({
            "schema_id": ROLE_RUN_DETAILS,
            "run_id": context.run_id, "incident_id": context.incident_id,
            "scenario_run": _scenario_artifact(progress.scenario),
            "initial_state": ingestion.initial_state, "ingestion_deltas": ingestion.accepted_deltas,
            "role_initial_state": ingestion.current_state,
            "role_deltas": history.accepted_deltas if history is not None else (),
            "final_state": state, "stored_evidence": ingestion.stored_evidence_records,
            "stages": [{**asdict(stage), "tool_executions": [
                {**asdict(tool), "result": tool.result.model_dump(mode="json") if tool.result is not None else None}
                for tool in stage.tool_executions
            ]} for stage in observed.stages] if observed is not None else [],
            "calls": calls, "output_contexts": contexts, "acceptance": acceptance, "source_reads": read_recorder.reads,
        })
        failure = outcome.failure
        assert isinstance(checked.config_hash, FiveRoleConfigHash)
        assert isinstance(checked.comparison_inputs_hash, FiveRoleSharedSettingsHash)
        record = FiveRoleRunRecord(
            schema_id=ROLE_RUN, run_id=context.run_id,
            config_id=checked.config_id, suite_id=checked.suite_id, batch_id=checked.batch_id,
            configuration=B3, config_hash=checked.config_hash,
            comparison_inputs_hash=checked.comparison_inputs_hash,
            scenario_id=source.scenario_id, scenario_input_id=source.scenario_input_id,
            scenario_instance_id=source.scenario_instance_id, evidence_variant=source.evidence_variant,
            repetition_index=checked.repetition_index, trace_id=context.trace_id, incident_id=context.incident_id,
            started_at=outcome.started_at, finished_at=outcome.finished_at, duration_ms=outcome.duration_ms,
            execution_status=outcome.status, final_outcome=outcome.final_outcome,
            failure_class=failure[0] if failure else None, failure_details=failure[1] if failure else None,
            retry_of_run_id=outcome.retry_of_run_id, execution_ref=f"runs/{context.run_id}/execution.json",
            trace_ref=f"runs/{context.run_id}/trace.json",
            ingestion_trace_ref=f"runs/{context.run_id}/ingestion-trace.json", usage=role_usage(execution),
            final_state=bind_incident_state(state), seed_observations="per_call_in_execution_record",
        )
        action = trace.read_trace()
        ingestion_action = ingestion_trace.read_trace()
        assert isinstance(action, FiveRoleTrace) and isinstance(ingestion_action, FiveRoleTrace)
        return RoleAttemptResult(record, execution, source, action, ingestion_action)

    return await run_attempt_lifecycle(environment, incident_id=role_incident_id(checked),
        reserve=log.reserve, add=log.add, build=build, prepare=prepare, execute=execute,
        retry_of_run_id=retry_of_run_id)
