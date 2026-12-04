"""Check saved role calls against their original sources."""

import asyncio
from dataclasses import asdict, replace
from datetime import datetime

from pydantic import BaseModel

from incident_platform.agents.checked_role_workflow import build_checked_role_workflow
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import WORKFLOW_COMPLETED
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.experiments.inputs.input_hashes import check_and_encode_hash_input
from incident_platform.experiments.inputs.role_settings import (
    FiveRoleRunSettings,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.runs.role_runner import (
    RoleAttemptEnvironment,
    RoleAttemptResult,
    _WorkflowObservation,
    role_incident_id,
)
from incident_platform.experiments.sources.role_sources import (
    ContextReaderWithLog,
    EvaluationReaderWithLog,
    SourceReaderWithLog,
    SourceReadRecorder,
    record_tool_source_reads,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import (
    _accepted_outcome,
    _check_state_actions,
    _source_records,
)
from incident_platform.experiments.storage.role_records import (
    RoleExecutionRecord,
    StageObservation,
    role_usage,
)
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    InferenceRequest,
    InferenceResult,
    RunContext,
)
from incident_platform.inference.port import InferencePort
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import ExecutionCounts
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import AddEvidenceRef, DeltaActor
from incident_platform.state.evidence_session import STATE_BUILDER_ID, EvidenceStateHistory
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import apply_state_delta
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    TRACE_DECISION_ACCEPTED,
    AgentActor,
    AvailableInput,
    DecisionResult,
    FinishedEvent,
    InputRef,
    LlmOperation,
    StartedEvent,
    StateBasis,
    StateOperation,
)
from incident_platform.tracing.session import TraceSession


def typed_bytes(model: BaseModel) -> bytes:
    return check_and_encode_hash_input(model.model_dump(mode="json", exclude_unset=True))


def ingestion_history(config: FiveRoleRunSettings, attempt: RoleAttemptResult) -> EvidenceStateHistory:
    record, execution, source = attempt.record, attempt.execution, attempt.planned_scenario
    specific = config.configuration_specific
    assert isinstance(specific, RoleConfigurationSpecific)
    initial = specific.initial_state_declarations.build(record.run_id, record.incident_id)
    if typed_bytes(initial) != typed_bytes(execution.initial_state):
        raise ExportIntegrityError("initial State differs from saved declarations")
    expected = _source_records(record, execution, config, source)
    actual = execution.stored_evidence
    scenario_observation = execution.scenario_run.get("scenario_run")
    if isinstance(scenario_observation, dict):
        outcomes = scenario_observation.get("outcomes")
        assert isinstance(outcomes, list)  # Independently checked by _source_records above.
        confirmed_ids = {event.evidence_input.evidence_id for event, outcome in zip(source.events, outcomes)
                         if _accepted_outcome(outcome)}
        if len(actual) < len(confirmed_ids):
            raise ExportIntegrityError("The saved evidence is missing a delivery that the app accepted.")
    if len(actual) > len(expected) or any(typed_bytes(a) != typed_bytes(e) for a, e in zip(actual, expected)):
        raise ExportIntegrityError("accepted evidence differs from the actually delivered prefix")
    if execution.reasoning_input is not None and len(actual) != len(expected):
        raise ExportIntegrityError("The role result is missing evidence that the app received.")
    state = initial
    for index, delta in enumerate(execution.ingestion_deltas):
        if index >= len(actual) or delta.actor != DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None):
            raise ExportIntegrityError("ingestion delta differs from registered evidence/actor")
        if (len(delta.changes) != 1 or not isinstance(delta.changes[0], AddEvidenceRef)
            or (delta.changes[0].evidence_ref.run_id, delta.changes[0].evidence_ref.evidence_id)
            != (record.run_id, actual[index].evidence_id)):
            raise ExportIntegrityError("automatic ingestion may only register its next accepted record")
        state = apply_state_delta(state, delta)
    if typed_bytes(state) != typed_bytes(execution.role_initial_state):
        raise ExportIntegrityError("ingestion final State differs from role-entry State")
    if execution.stages and len(execution.ingestion_deltas) != len(actual):
        raise ExportIntegrityError("roles cannot precede complete evidence registration")
    history = EvidenceStateHistory(initial, execution.ingestion_deltas, state, bind_incident_state(state), actual, (), ())
    if execution.ingestion_deltas and not attempt.ingestion_trace.events:
        raise ExportIntegrityError("the ingestion record needs its state changes")
    _check_state_actions(record, attempt.ingestion_trace, history, None)
    if any(not isinstance(e.basis, StateBasis) or not isinstance(e.details.operation, StateOperation)
           for e in attempt.ingestion_trace.events):
        raise ExportIntegrityError("ingestion trace has another input representation")
    return history


def check_role_observations(config: FiveRoleRunSettings, attempt: RoleAttemptResult) -> None:
    record, execution, trace = attempt.record, attempt.execution, attempt.action_trace
    if (record.run_id, record.incident_id) != (execution.run_id, execution.incident_id):
        raise ExportIntegrityError("execution observation belongs to another run")
    if record.incident_id != role_incident_id(config):
        raise ExportIntegrityError("incident identity differs from saved configuration")
    for name in ("config_id", "suite_id", "batch_id", "configuration", "repetition_index", "config_hash", "comparison_inputs_hash"):
        if getattr(record, name) != getattr(config, name):
            raise ExportIntegrityError("run differs from exact saved configuration")
    for name in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"):
        if getattr(record, name) != getattr(config.scenario, name):
            raise ExportIntegrityError("run differs from exact scenario selection")
    if attempt.ingestion_trace.trace_id == trace.trace_id or trace.trace_id != record.trace_id:
        raise ExportIntegrityError("trace identities collide or differ from the run")
    specific = config.configuration_specific
    assert isinstance(specific, RoleConfigurationSpecific)
    for observed in (trace, attempt.ingestion_trace):
        if ((observed.run_id, observed.incident_id) != (record.run_id, record.incident_id)
            or observed.config.config_id != config.config_id or observed.config.config_hash != config.config_hash
            or observed.retry_of_run_id != record.retry_of_run_id
            or observed.limits != specific.resources.trace_limits):
            raise ExportIntegrityError("trace differs from saved run scope/limits")
    if typed_bytes(role_usage(execution)) != typed_bytes(record.usage):
        raise ExportIntegrityError("run measurements differ from saved actual calls")
    if record.final_state != bind_incident_state(execution.final_state):
        raise ExportIntegrityError("The final state reference differs from the saved state.")
    requests = tuple(r for stage in execution.stages for r in stage.requests)
    for stage in execution.stages:
        role = next(r for r in specific.resources.roles if r.role_id == stage.role_id)
        for request in stage.requests:
            if (request.context.role != role.role_id
                or typed_bytes(request.model) != typed_bytes(config.common_factors.model)
                or typed_bytes(request.settings) != typed_bytes(config.common_factors.inference.settings)
                or request.timeout_ms != config.common_factors.inference.timeout_ms
                or request.prompt != role.prompt or request.allowed_tools != role.allowed_tools):
                raise ExportIntegrityError("actual role request differs from saved effective resources")
    calls = {c.call_id: c for c in execution.calls}
    if any(c.call_id not in {r.call_id for r in requests} for c in execution.calls):
        raise ExportIntegrityError("call observation has no actual role request")
    for stage in execution.stages:
        for observed_result in stage.inference_results:
            actual_result = calls.get(observed_result.call_id)
            if actual_result is None or typed_bytes(actual_result) != typed_bytes(observed_result):
                raise ExportIntegrityError("stage result differs from actual saved call")
    observed_order = tuple(r.call_id for r in requests if r.call_id in calls)
    if observed_order != tuple(c.call_id for c in execution.calls):
        raise ExportIntegrityError("recorded call order differs from requests")
    starts = [e for e in trace.events if isinstance(e, StartedEvent) and isinstance(e.details.operation, LlmOperation)]
    if len(starts) != len(requests):
        raise ExportIntegrityError("the number of role requests differs from the number of saved calls")
    finishes = {e.action_id: e for e in trace.events if isinstance(e, FinishedEvent)}
    for request, start in zip(requests, starts, strict=True):
        assert isinstance(start.details.operation, LlmOperation)
        scope = InferenceTraceScope(actor=start.actor, basis=start.basis,
            request_input=AvailableInput(status="available", reference=InputRef(
                input_id=request.call_id, representation="inference_request")),
            parent_action_id=start.parent_action_id, retry_of_action_id=None)
        request_observation = _request_observation(request, scope)
        if (request.context.trace_id != record.trace_id
            or not isinstance(start.actor, AgentActor) or start.actor.role is None
            or start.actor.role.role_id != request.context.role
            or start.details.operation.request != request_observation):
            raise ExportIntegrityError("trace request differs from actual role call")
        call = calls.get(request.call_id)
        finished = finishes.get(start.action_id)
        if call is not None:
            if call.context != request.context or call.requested_model != request.model:
                raise ExportIntegrityError("call/result scope differs")
            # A cancelled call records that the result is unavailable, while
            # the inference port separately keeps its actual interrupted result.
            if call.status != CALL_CANCELLED and finished is not None:
                call_observation = _observation(call, request, request_observation)
                if typed_bytes(finished.details.result) != typed_bytes(call_observation.result):
                    raise ExportIntegrityError("trace result differs from actual call observation")
        if record.execution_status == RUN_COMPLETED and (call is None or finished is None):
            raise ExportIntegrityError("completed attempt lacks a call result/finish")
    acceptance = execution.acceptance
    if record.execution_status != RUN_COMPLETED:
        if acceptance is not None and acceptance.result is not None and acceptance.result.output is not None:
            raise ExportIntegrityError("failed prefix cannot publish accepted content")
        if any(isinstance(e, FinishedEvent) and isinstance(e.details.result, DecisionResult)
               and e.details.result.disposition == TRACE_DECISION_ACCEPTED for e in trace.events):
            raise ExportIntegrityError("failed prefix cannot publish accepted final semantics")
    else:
        if acceptance is None or acceptance.result is None:
            raise ExportIntegrityError("completed roles need their actual acceptance observation")
        expected = {ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION, INFORMATION_REQUIRED: INFORMATION_REQUIRED,
                    HUMAN_HANDOFF: HUMAN_HANDOFF}.get(acceptance.result.outcome)
        if record.final_outcome != expected:
            raise ExportIntegrityError("run final outcome differs from acceptance")


class _RecordedPort(InferencePort):
    def __init__(self, config: FiveRoleRunSettings, execution: RoleExecutionRecord) -> None:
        # No adapter is used by invoke; matching provider/limits are saved declarations,
        # not an assertion of authentic provider execution.
        self._provider = config.common_factors.model.provider
        self._limits = config.common_factors.inference.limits
        self.requests = tuple(r for stage in execution.stages for r in stage.requests)
        self.calls = execution.calls
        self.position = 0

    @property
    def provider(self) -> str:
        return self._provider

    async def invoke(self, request: InferenceRequest) -> InferenceResult:
        index = self.position
        if index >= len(self.requests) or index >= len(self.calls):
            raise ExportIntegrityError("historical replay requested an unrecorded call")
        if typed_bytes(request) != typed_bytes(self.requests[index]):
            raise ExportIntegrityError("historical replay request differs from saved actual input")
        result = self.calls[index]
        if result.call_id != request.call_id:
            raise ExportIntegrityError("historical replay call order differs")
        self.position += 1
        if result.status == CALL_CANCELLED:
            raise asyncio.CancelledError("saved cancellation observation")
        return InferenceResult.model_validate(result)


async def replay_completed_roles(config: FiveRoleRunSettings, attempt: RoleAttemptResult,
                                 environment: RoleAttemptEnvironment) -> int:
    """Recompute sources and transitions, using recorded claim checks, not a new assessor."""
    execution = attempt.execution
    ingestion = ingestion_history(config, attempt)
    check_role_observations(config, attempt)
    if attempt.record.execution_status != RUN_COMPLETED:
        # Failed prefixes never become accepted content through inspection.
        state = ingestion.current_state
        for delta in execution.role_deltas:
            state = apply_state_delta(state, delta)
        if typed_bytes(state) != typed_bytes(execution.final_state):
            raise ExportIntegrityError("historical failed-prefix State replay differs")
        return 0
    if any(call.status != CALL_COMPLETED for call in execution.calls):
        raise ExportIntegrityError("completed fixed workflow includes failed inference")
    port = _RecordedPort(config, execution)
    context = execution.reasoning_input.context if execution.reasoning_input is not None else None
    if context is None:
        raise ExportIntegrityError("completed workflow lacks role input")
    context = RunContext(run_id=context.run_id, incident_id=context.incident_id,
        trace_id=context.trace_id, state_version=None, role=None)
    runtime = environment.resources(context, ingestion)
    read_recorder = SourceReadRecorder([])
    reader = SourceReaderWithLog(runtime.source_reader, context.run_id, ingestion.stored_evidence_records, read_recorder)
    resources = replace(runtime, source_reader=reader,
        evaluation_reader=EvaluationReaderWithLog(runtime.evaluation_reader, read_recorder),
        context_service=ContextReaderWithLog(runtime.context_service, runtime.dt_sources, read_recorder)
        if runtime.context_service is not None else None,
        tools=replace(runtime.tools, registry=record_tool_source_reads(runtime.tools.registry, reader, runtime.dt_sources, read_recorder)))
    specific = config.configuration_specific
    assert isinstance(specific, RoleConfigurationSpecific)
    session = RoleStateSession(ingestion.current_state, {
        (execution.run_id, r.evidence_id): r for r in ingestion.stored_evidence_records
    }, source_reader=resources.source_reader, evaluation_reader=resources.evaluation_reader,
        context_service=resources.context_service, source_material_policy=specific.resources.source_material_policy)
    ids = iter(identity for event in attempt.action_trace.events for identity in (
        (event.action_id, event.event_id) if isinstance(event, StartedEvent) else (event.event_id,)))
    call_ids = iter(request.call_id for request in port.requests)
    trace_doc = attempt.action_trace.model_dump(mode="python")
    trace_doc.update(events=(), trace_status="open")
    trace = TraceSession(type(attempt.action_trace).model_validate(trace_doc), new_id=lambda: next(ids),
                         clock=lambda: datetime.fromisoformat(attempt.record.started_at), monotonic=lambda: 0.0)
    contexts: list[FullOutputContext] = []

    def output_context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
        supplied = FullOutputContext.model_validate(resources.output_context(state, counts))
        contexts.append(supplied)
        return supplied

    observer = _WorkflowObservation()
    workflow = build_checked_role_workflow(config, attempt.planned_scenario,
        replay_origin=environment.replay_origin, state_session=session, port=port, trace=trace,
        tools=resources.tools, output_context=output_context, new_call_id=lambda: next(call_ids), recorder=observer)
    result = await workflow.run()
    if port.position != len(port.calls) or port.position != len(port.requests):
        raise ExportIntegrityError(f"historical replay left unused or missing call observations: {port.position}; {[(s.status, s.error_code) for s in result.stages]}")
    if result.status != WORKFLOW_COMPLETED or result.acceptance is None:
        raise ExportIntegrityError("The independent sources do not confirm the saved workflow result.")
    from incident_platform.output.acceptance_record import acceptance_record
    from incident_platform.output.full_acceptance import FullAttemptAcceptance
    expected_acceptance = execution.acceptance
    assert expected_acceptance is not None
    actual_context = workflow.executor.acceptance_context
    if actual_context is None:
        raise ExportIntegrityError("historical assessment-entry context is missing")
    actual_acceptance = acceptance_record(execution.run_id, execution.incident_id, FullAttemptAcceptance(
        config.common_factors.acceptance, actual_context, result.acceptance,
    ))
    if typed_bytes(actual_acceptance) != typed_bytes(expected_acceptance):
        raise ExportIntegrityError("historical output/validation/claim checks differ from replay")
    if typed_bytes(result.history.current_state) != typed_bytes(execution.final_state) or tuple(
        typed_bytes(delta) for delta in result.history.accepted_deltas
    ) != tuple(typed_bytes(delta) for delta in execution.role_deltas):
        raise ExportIntegrityError("role proposals differ from accepted State history")
    for actual, expected in zip(result.stages, execution.stages, strict=True):
        stage = StageObservation.model_validate({**asdict(actual), "tool_executions": [
            {**asdict(tool), "result": tool.result.model_dump(mode="json") if tool.result is not None else None}
            for tool in actual.tool_executions]})
        if typed_bytes(stage) != typed_bytes(expected):
            raise ExportIntegrityError("stage/tool observations differ from independent replay")
    if tuple(typed_bytes(c) for c in contexts) != tuple(typed_bytes(c) for c in execution.output_contexts):
        raise ExportIntegrityError("output context selection/order differs from actual replay")
    if tuple(typed_bytes(r) for r in read_recorder.reads) != tuple(typed_bytes(r) for r in execution.source_reads):
        raise ExportIntegrityError("The saved source files or file list differ from those returned by the original readers.")
    replayed_events = trace.read_trace().events
    if len(replayed_events) != len(attempt.action_trace.events):
        raise ExportIntegrityError("role trace event cardinality differs from replay")
    for replayed, recorded in zip(replayed_events, attempt.action_trace.events, strict=True):
        left, right = replayed.model_dump(mode="json"), recorded.model_dump(mode="json")
        # Wall-clock/monotonic observations are saved, not reconstructed measurements.
        for event in (left, right):
            event.pop("recorded_at")
            event["details"].pop("duration_ms", None)
        if check_and_encode_hash_input(left) != check_and_encode_hash_input(right):
            raise ExportIntegrityError("role trace semantics differ from isolated replay")
    return port.position
