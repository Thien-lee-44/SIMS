"""B3 strategy over the common attempt lifecycle and actual scenario ingestion."""

import hashlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import FixedWorkflow, FixedWorkflowResult, WorkflowTools
from incident_platform.digital_twin.context_ports import RetainedContextSources
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.experiments.acceptance_record import acceptance_record
from incident_platform.experiments.b2 import B2StateHistory, B2StateSession
from incident_platform.experiments.batch import BatchPreflightError, _InMemoryAttemptLog
from incident_platform.experiments.fixed_role_config import (
    ExperimentConfigV4,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.fixed_role_hashes import ConfigHashV4, SharedHashV4
from incident_platform.experiments.fixed_role_identities import verify_identities_v4
from incident_platform.experiments.fixed_role_workflow import build_frozen_fixed_workflow
from incident_platform.experiments.full_acceptance import FullAttemptAcceptance
from incident_platform.experiments.identities import _canonical, _scenario_snapshot
from incident_platform.experiments.role_records import RoleExecutionRecord, RunRecordV4, role_usage
from incident_platform.experiments.role_sources import (
    CapturedContexts,
    CapturedEvaluations,
    CapturedReader,
    SourceCapture,
    capture_registry,
)
from incident_platform.experiments.runner import (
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
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.inference.model import InferenceResult, RunContext
from incident_platform.inference.port import InMemoryCallRecorder
from incident_platform.output.full_validator import ExecutionCounts, FullOutputContext
from incident_platform.scenario.catalog import ValidatedCatalog, select_catalog_release
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.sop.source_context import EvaluationOwner, SopSourceReader
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.model import IncidentState
from incident_platform.tracing.model import ConfigRefV4, TraceRecordV4
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class RoleRuntimeResources:
    source_reader: SopSourceReader
    evaluation_owner: EvaluationOwner
    context_service: ContextService | None
    tools: WorkflowTools
    output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext]
    dt_sources: RetainedContextSources | None = None


ResourceFactory = Callable[[RunContext, B2StateHistory], RoleRuntimeResources]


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
    record: RunRecordV4
    execution: RoleExecutionRecord
    planned_scenario: ScenarioDefinition
    action_trace: TraceRecordV4
    ingestion_trace: TraceRecordV4


class InMemoryRoleAttemptLog(_InMemoryAttemptLog[RoleAttemptResult]):
    """Existing collision-safe reservation lifecycle, with exact role observations."""


class _WorkflowObservation:
    def __init__(self) -> None:
        self.result: FixedWorkflowResult | None = None

    def record(self, result: FixedWorkflowResult) -> None:
        if self.result is not None:
            raise RuntimeError("workflow observation already retained")
        self.result = result


def role_incident_id(config: ExperimentConfigV4) -> str:
    digest = hashlib.sha256(f"{config.suite_id}/{config.batch_id}/{config.config_id}".encode())
    return "inc-" + digest.hexdigest()[:24]


def role_source(config: ExperimentConfigV4, environment: RoleAttemptEnvironment) -> ScenarioDefinition:
    scenario = config.scenario
    (seed,) = select_catalog_release(environment.catalog, ((scenario.scenario_id, scenario.scenario_version),))
    source = _scenario_snapshot(generate_variant(snapshot_scenario_base(seed.base), scenario.evidence_variant).instance)
    verify_identities_v4(config, source, replay_origin=environment.replay_origin)
    return source


def role_trace(config: ExperimentConfigV4, context: RunContext, environment: RoleAttemptEnvironment,
               retry_of_run_id: str | None) -> TraceSession:
    specific = config.configuration_specific
    assert isinstance(specific, RoleConfigurationSpecific)
    assert isinstance(config.config_hash, ConfigHashV4)
    return TraceSession(TraceRecordV4(
        schema_id="trace_record", schema_version="4.0.0", run_id=context.run_id,
        trace_id=context.trace_id, incident_id=context.incident_id,
        config=ConfigRefV4(schema_id="experiment_config", schema_version="4.0.0",
                          config_id=config.config_id, config_hash=config.config_hash),
        retry_of_run_id=retry_of_run_id, capture_status="open",
        limits=specific.resources.trace_limits, events=(),
    ), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)


async def run_role_attempt(
    config: ExperimentConfigV4, environment: RoleAttemptEnvironment, log: InMemoryRoleAttemptLog,
    *, retry_of_run_id: str | None = None,
) -> RoleAttemptResult:
    checked = ExperimentConfigV4.model_validate(config)
    specific = checked.configuration_specific
    if checked.configuration != "B3" or not isinstance(specific, RoleConfigurationSpecific):
        raise BatchPreflightError("role adapter requires fixed B3 config4")
    source = role_source(checked, environment)
    prior = [a for a in log.attempts if a.record.config_id == checked.config_id]
    retry = checked.common_factors.inference.retry
    if prior:
        if (retry_of_run_id != prior[-1].record.run_id or len(prior) >= retry.max_attempts
            or prior[-1].record.failure_class not in retry.retry_on
            or any(a.record.config_hash != checked.config_hash
                   or _canonical(a.planned_scenario.model_dump(mode="json", exclude_unset=True))
                   != _canonical(source.model_dump(mode="json", exclude_unset=True))
                   for a in prior)):
            raise BatchPreflightError("retry differs from retained frozen attempt or retry bounds")
    elif retry_of_run_id is not None:
        raise BatchPreflightError("retry parent is unavailable")
    probe = environment.port_factory(InMemoryCallRecorder())
    common = checked.common_factors
    if (probe.provider != common.model.provider or probe.limits != common.inference.limits
        or common.inference.timeout_ms > probe.limits.max_timeout_ms):
        raise BatchPreflightError("role port differs from frozen provider/limits")
    builder: B2StateSession
    trace: TraceSession
    ingestion_trace: TraceSession
    workflow: FixedWorkflow | None = None
    observation = _WorkflowObservation()
    contexts: list[FullOutputContext] = []
    capture = SourceCapture([])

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
        builder = B2StateSession(initial, actor=DeltaActor(
            kind="service", actor_id="b2-state-builder", role=None,
        ), new_delta_id=environment.new_id, created_at=lambda: _utc_text(environment.clock()),
            trace=ingestion_trace)

    async def execute(context: RunContext, recorder: InMemoryCallRecorder, progress: _Progress,
                      finish: _Finish[RoleAttemptResult]) -> RoleAttemptResult:
        nonlocal workflow
        builder.begin_scenario()
        seed = environment.catalog.find(source.scenario_id, source.scenario_version)
        assert seed is not None
        loaded = LoadedScenario(ScenarioRunContext(
            source.scenario_id, source.scenario_version, source.scenario_instance_id,
            source.evidence_variant, seed.path,
        ), source.events)
        progress.scenario = await _run_prepared_scenario(
            loaded, builder, ReplayConfig(environment.replay_origin, "unpaced"),
            clock=environment.clock, monotonic=environment.monotonic,
            new_run_id=lambda: context.run_id,
        )
        if progress.scenario.execution_status != "completed":
            return finish("failed", ("scenario_failed", _scenario_failure(progress.scenario)))
        rejected = _rejected_deliveries(progress.scenario)
        if rejected:
            return finish("failed", ("scenario_failed", {"code": "INGESTION_REJECTED_EVENTS", "events": rejected}))
        history = builder.history
        resources = environment.resources(context, history)
        reader = CapturedReader(resources.source_reader, context.run_id, history.canonical_evidence_records, capture)
        resources = replace(resources, source_reader=reader,
            evaluation_owner=CapturedEvaluations(resources.evaluation_owner, capture),
            context_service=CapturedContexts(resources.context_service, resources.dt_sources, capture)
            if resources.context_service is not None else None,
            tools=replace(resources.tools, registry=capture_registry(
                resources.tools.registry, reader, resources.dt_sources, capture,
            )))
        session = RoleStateSession(history.current_state, {
            (context.run_id, record.evidence_id): record for record in history.canonical_evidence_records
        }, source_reader=resources.source_reader, evaluation_owner=resources.evaluation_owner,
            context_service=resources.context_service,
            source_material_policy=specific.resources.source_material_policy)

        def output_context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
            selected = FullOutputContext.model_validate(resources.output_context(state, counts))
            available = {(context.run_id, record.evidence_id, record.schema_version)
                         for record in history.canonical_evidence_records}
            if (selected.run_id, selected.incident_id) != (context.run_id, context.incident_id) or any(
                (ref.run_id, ref.evidence_id, ref.schema_version) not in available
                for ref in selected.evidence_sources
            ):
                raise ValueError("output context cites evidence outside canonical ingestion")
            contexts.append(selected)
            return selected

        workflow = build_frozen_fixed_workflow(
            checked, source, replay_origin=environment.replay_origin, state_session=session,
            port=environment.port_factory(recorder), trace=trace, tools=resources.tools,
            output_context=output_context, new_call_id=environment.new_id, recorder=observation,
        )
        progress.stage = "inference"
        result = await workflow.run()
        if result.status != "completed" or result.acceptance is None:
            calls = recorder.results
            if calls and calls[-1].status == "timeout":
                return finish("timeout", ("timeout", {"stage": "roles"}))
            if calls and calls[-1].status == "provider_error":
                return finish("failed", ("provider_error", {"stage": "roles"}))
            return finish("failed", ("runner_error", {"stage": "roles"}))
        outcome = result.acceptance.outcome
        terminal = {"accepted_recommendation": "final_recommendation", "information_required": "information_required",
                    "human_handoff": "human_handoff"}.get(outcome)
        if terminal is None:
            return finish("failed", ("invalid_output", {"stage": "acceptance"}))
        return finish("completed", None, terminal)

    def build(context: RunContext, progress: _Progress, calls: tuple[InferenceResult, ...],
              outcome: _Outcome) -> RoleAttemptResult:
        ingestion = builder.history
        observed = observation.result
        history = observed.history if observed is not None else (
            workflow.state_session.history if workflow is not None else None
        )
        state = history.current_state if history is not None else ingestion.current_state
        acceptance = None
        if observed is not None and observed.acceptance is not None:
            selected = workflow.acceptance_context if workflow is not None else None
            if selected is None:
                raise ValueError("acceptance lacks its actual context")
            acceptance = acceptance_record(context.run_id, context.incident_id, FullAttemptAcceptance(
                common.acceptance, selected, observed.acceptance,
            ))
        execution = RoleExecutionRecord.model_validate({
            "schema_id": "role_execution", "schema_version": "1.0.0",
            "run_id": context.run_id, "incident_id": context.incident_id,
            "scenario_run": _scenario_artifact(progress.scenario),
            "initial_state": ingestion.initial_state, "ingestion_deltas": ingestion.accepted_deltas,
            "role_initial_state": ingestion.current_state,
            "role_deltas": history.accepted_deltas if history is not None else (),
            "final_snapshot": state, "canonical_evidence": ingestion.canonical_evidence_records,
            "stages": [{**asdict(stage), "tool_executions": [
                {**asdict(tool), "result": tool.result.model_dump(mode="json") if tool.result is not None else None}
                for tool in stage.tool_executions
            ]} for stage in observed.stages] if observed is not None else [],
            "calls": calls, "output_contexts": contexts, "acceptance": acceptance, "source_reads": capture.reads,
        })
        failure = outcome.failure
        assert isinstance(checked.config_hash, ConfigHashV4)
        assert isinstance(checked.shared_factors_fingerprint, SharedHashV4)
        record = RunRecordV4(
            schema_id="run_record", schema_version="4.0.0", run_id=context.run_id,
            config_id=checked.config_id, suite_id=checked.suite_id, batch_id=checked.batch_id,
            configuration="B3", config_hash=checked.config_hash,
            shared_factors_fingerprint=checked.shared_factors_fingerprint,
            scenario_id=source.scenario_id, scenario_version=source.scenario_version,
            scenario_instance_id=source.scenario_instance_id, evidence_variant=source.evidence_variant,
            repetition_index=checked.repetition_index, trace_id=context.trace_id, incident_id=context.incident_id,
            started_at=outcome.started_at, finished_at=outcome.finished_at, duration_ms=outcome.duration_ms,
            execution_status=outcome.status, terminal_outcome=outcome.terminal_outcome,
            failure_class=failure[0] if failure else None, failure_details=failure[1] if failure else None,
            retry_of_run_id=outcome.retry_of_run_id, execution_ref=f"runs/{context.run_id}/execution.json",
            trace_ref=f"runs/{context.run_id}/trace.json",
            ingestion_trace_ref=f"runs/{context.run_id}/ingestion-trace.json", usage=role_usage(execution),
            final_state=bind_incident_state(state), seed_observations="per_call_in_execution_record",
        )
        action = trace.snapshot()
        ingestion_action = ingestion_trace.snapshot()
        assert isinstance(action, TraceRecordV4) and isinstance(ingestion_action, TraceRecordV4)
        return RoleAttemptResult(record, execution, source, action, ingestion_action)

    return await run_attempt_lifecycle(environment, incident_id=role_incident_id(checked),
        reserve=log.reserve, add=log.add, build=build, prepare=prepare, execute=execute,
        retry_of_run_id=retry_of_run_id)
