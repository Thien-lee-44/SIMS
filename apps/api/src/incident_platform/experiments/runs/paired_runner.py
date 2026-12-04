"""Run B1 with evidence and B2 with incident state."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime

from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.experiments.inputs.input_hashes import _copy_checked_scenario
from incident_platform.experiments.inputs.paired_hashes import check_raw_and_state_hashes
from incident_platform.experiments.runs.evidence_attempt import (
    AttemptArtifacts,
    AttemptEnvironment,
    OutputCheck,
    _attempt_artifacts,
    _AttemptInput,
    _Outcome,
    _Progress,
    _record_fields,
    _run_attempt,
)
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    _check_environment,
    _InMemoryAttemptLog,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.runs.save_state_for_run import SavedEvidenceStateSession
from incident_platform.experiments.storage.paired_records import (
    RAW_AND_STATE_RUN_RECORD_KIND,
    B2ConfigurationSpecific,
    RawAndStateRunRecord,
    RawAndStateRunSettings,
    dump_raw_and_state_record,
    dump_raw_and_state_settings,
    parse_raw_and_state_record,
    parse_raw_and_state_settings,
)
from incident_platform.inference.model import (
    InferenceRequest,
    InferenceResult,
    Message,
    RunContext,
    messages_with_json_input,
)
from incident_platform.inference.port import InferencePort, InMemoryCallRecorder
from incident_platform.output.full_acceptance import (
    FullAcceptanceBinding,
    FullAttemptAcceptance,
    OutputAcceptanceSession,
)
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.policy import ACCEPTANCE_POLICY_ID
from incident_platform.persistence import PostgresStore
from incident_platform.scenario.catalog import select_scenario_inputs
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import ScenarioRunRecord, _run_prepared_scenario
from incident_platform.scenario.scheduler import EvidenceSender, ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.evidence_session import (
    STATE_BUILDER_ID,
    EvidenceStateHistory,
    EvidenceStateSession,
)
from incident_platform.state.model import IncidentState
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    OPERATION_ERROR,
    TraceValidationError,
)
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    RAW_AND_STATE_TRACE_KIND,
    RAW_EVIDENCE_TRACE_BASIS,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_CANCELLED_REASON,
    AgentActor,
    AvailableInput,
    InputRef,
    LlmOperation,
    RawAndStateSettingsReference,
    RawAndStateTrace,
    RawEvidenceBasis,
    StateBasis,
    TraceLimits,
)
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class PairedRunAttempt:
    record: RawAndStateRunRecord
    artifacts: AttemptArtifacts
    planned_scenario: ScenarioDefinition
    state_history: EvidenceStateHistory | None
    action_trace: RawAndStateTrace
    acceptance: FullAttemptAcceptance | None = None


class PairedAttemptLog(_InMemoryAttemptLog[PairedRunAttempt]):
    """Every started attempt and its collision-safe reservations, shared with B1 policy."""


def _retry_preflight(
    config: RawAndStateRunSettings,
    log: PairedAttemptLog,
    retry_of_run_id: str | None,
    source: ScenarioDefinition,
    prompt_text: str,
    trace_limits: TraceLimits,
) -> None:
    prior = [a for a in log.attempts if a.record.config_id == config.config_id]
    if retry_of_run_id is None:
        if prior:
            raise BatchPreflightError("the configuration already has an original attempt")
        return
    if not prior or prior[-1].record.run_id != retry_of_run_id:
        raise BatchPreflightError("retry must reference this configuration's latest logged attempt")
    policy = config.common_factors.inference.retry
    for attempt in prior:
        record = parse_raw_and_state_record(dump_raw_and_state_record(attempt.record))
        saved_scenario = _copy_checked_scenario(attempt.planned_scenario)
        if saved_scenario != source or attempt.action_trace.limits != trace_limits:
            raise BatchPreflightError("retry changed the source or the limits on recorded data")
        request = attempt.artifacts.reasoning_input
        if request is not None and request.messages[0].content != prompt_text:
            raise BatchPreflightError("retry changed its saved prompt text")
        if (
            record.config_hash != config.config_hash
            or record.comparison_inputs_hash != config.comparison_inputs_hash
            or (record.suite_id, record.batch_id) != (config.suite_id, config.batch_id)
        ):
            raise BatchPreflightError("retry differs from its saved configuration")
    if prior[-1].record.failure_class not in policy.retry_on or len(prior) >= policy.max_attempts:
        raise BatchPreflightError("retry is outside the saved retry policy")


async def run_paired_attempt(
    config: RawAndStateRunSettings,
    environment: AttemptEnvironment,
    log: PairedAttemptLog,
    *,
    trace_limits: TraceLimits,
    retry_of_run_id: str | None = None,
    b2_store: PostgresStore | None = None,
    acceptance: FullAcceptanceBinding | None = None,
) -> PairedRunAttempt:
    """Resolve and verify planned sources before IDs, ingestion or inference effects.

    This adapter supplies the incident state for reasoning and records what happened.
    The optional output check adds an independent review; tool
    workflows and durable acceptance companions remain separate integrations.
    """
    checked = parse_raw_and_state_settings(dump_raw_and_state_settings(config))
    accepted_binding = acceptance.check_for_run(checked) if acceptance is not None else None
    if accepted_binding is None and checked.common_factors.validator.identity == ACCEPTANCE_POLICY_ID:
        raise BatchPreflightError("full acceptance configuration requires its installed binding")
    scenario = checked.scenario
    (seed,) = select_scenario_inputs(
        environment.catalog, ((scenario.scenario_id, scenario.scenario_input_id),)
    )
    source = _copy_checked_scenario(
        generate_variant(copy_scenario_base(seed.base), scenario.evidence_variant).instance
    )
    config_hash = check_raw_and_state_hashes(checked, source, replay_origin=environment.replay_origin)
    prompt = B1Prompt.model_validate(environment.prompt)
    if prompt.prompt != checked.configuration_specific.prompt:
        raise BatchPreflightError("prompt differs from the saved configuration")
    checked_environment = replace(
        environment,
        prompt=prompt,
        replay_origin=datetime.fromisoformat(checked.common_factors.replay.replay_origin),
    )
    _check_environment(checked, checked_environment, checked_environment.port_factory(InMemoryCallRecorder()))
    limits = TraceLimits.model_validate(trace_limits)
    _retry_preflight(checked, log, retry_of_run_id, source, prompt.system_text, limits)
    loaded = LoadedScenario(
        ScenarioRunContext(
            source.scenario_id,
            source.scenario_input_id,
            source.scenario_instance_id,
            source.evidence_variant,
            seed.path,
        ),
        source.events,
    )
    state_session: EvidenceStateSession | SavedEvidenceStateSession | None = None
    action_session: TraceSession | None = None
    acceptance_session: OutputAcceptanceSession | None = None

    def prepare_output(
        request: InferenceRequest, records: tuple[AnyEvidenceRecord, ...],
        state: IncidentState | None,
    ) -> InferenceRequest:
        nonlocal acceptance_session
        if accepted_binding is None:
            return request
        assert action_session is not None
        basis = (
            StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=bind_incident_state(state))
            if state is not None else RawEvidenceBasis(
                kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None, input=AvailableInput(
                    status="available", reference=InputRef(
                        input_id=request.call_id, representation="inference_request",
                    ),
                ),
            )
        )
        acceptance_session = OutputAcceptanceSession(
            accepted_binding, request, records, state, action_session, basis,
        )
        content = json.loads(request.messages[1].content)
        content["output_context"] = acceptance_session.context.model_dump(mode="json")
        return request.model_copy(update={"messages": (
            request.messages[0], Message(role="user", content=json.dumps(
                content, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )),
        )})

    async def validate_output(text: str) -> OutputCheck:
        if acceptance_session is None:
            raise RuntimeError("full acceptance input was not prepared")
        return await acceptance_session.assess(text)

    def inputs(context: RunContext) -> _AttemptInput:
        nonlocal state_session, action_session
        action_session = TraceSession(
            RawAndStateTrace(
                schema_id=RAW_AND_STATE_TRACE_KIND,
                run_id=context.run_id,
                trace_id=context.trace_id,
                incident_id=context.incident_id,
                config=RawAndStateSettingsReference(
                    config_id=checked.config_id,
                    config_hash=config_hash,
                ),
                retry_of_run_id=retry_of_run_id,
                trace_status="open",
                limits=limits,
                events=(),
            ),
            new_id=checked_environment.new_id,
            clock=checked_environment.clock,
            monotonic=checked_environment.monotonic,
        )
        specific = checked.configuration_specific
        if not isinstance(specific, B2ConfigurationSpecific):
            # The factory below builds the default B1 runner.
            return _b1_inputs(checked, checked_environment, context, prepare_output)
        initial = specific.initial_state_declarations.build(context.run_id, context.incident_id)
        actor = DeltaActor(kind="service", actor_id=STATE_BUILDER_ID, role=None)
        session: EvidenceStateSession | SavedEvidenceStateSession
        if b2_store is None:
            session = EvidenceStateSession(
                initial, actor=actor, new_delta_id=checked_environment.new_id,
                created_at=lambda: checked_environment.clock().isoformat(), trace=action_session,
            )
        else:
            session = SavedEvidenceStateSession(
                initial, store=b2_store, actor=actor, new_id=checked_environment.new_id,
                created_at=lambda: checked_environment.clock().isoformat(), trace=action_session,
            )
        state_session = session

        def request(scope: RunContext, call_id: str) -> InferenceRequest:
            inference = checked.common_factors.inference
            state = session.current_state
            result = InferenceRequest(
                call_id=call_id,
                context=scope.model_copy(update={"state_version": state.state_version}),
                model=checked.common_factors.model,
                settings=inference.settings.model_copy(
                    update={"seed": checked.randomness.requested_seed}
                ),
                prompt=prompt.prompt,
                messages=messages_with_json_input(operator_response_instructions(prompt.system_text, material=session.reasoning_input()), session.reasoning_input()),
                allowed_tools=(),
                timeout_ms=inference.timeout_ms,
            )
            return prepare_output(result, session.history.stored_evidence_records, state)

        return _AttemptInput(
            session,
            request,
            lambda: frozenset(ref.evidence_id for ref in session.current_state.evidence_refs),
        )

    async def execute(sender: EvidenceSender, context: RunContext) -> ScenarioRunRecord:
        if isinstance(sender, SavedEvidenceStateSession):
            # Storage effects begin after the runner reserves the
            # attempt. B1 never constructs or initializes a durable State session.
            await sender.initialize()
        return await _run_prepared_scenario(
            loaded,
            sender,
            ReplayConfig(checked_environment.replay_origin, "unpaced"),
            clock=checked_environment.clock,
            monotonic=checked_environment.monotonic,
            new_run_id=lambda: context.run_id,
        )

    async def invoke(port: InferencePort, request: InferenceRequest) -> InferenceResult:
        if action_session is None:
            raise RuntimeError("attempt input preparation did not create action tracing")
        basis = (
            StateBasis(
                kind=INCIDENT_STATE_TRACE_BASIS, state=bind_incident_state(state_session.current_state)
            )
            if state_session is not None
            else RawEvidenceBasis(
                kind=RAW_EVIDENCE_TRACE_BASIS,
                state_version=None,
                input=AvailableInput(
                    status="available",
                    reference=InputRef(
                        input_id=request.call_id,
                        representation="inference_request",
                    ),
                ),
            )
        )
        scope = InferenceTraceScope(
            actor=AgentActor(
                kind="agent", agent_id=checked.configuration_specific.agent, role=None
            ),
            basis=basis,
            request_input=AvailableInput(
                status="available",
                reference=InputRef(
                    input_id=request.call_id,
                    representation="inference_request",
                ),
            ),
            parent_action_id=None,
            retry_of_action_id=None,
        )
        observation = _request_observation(request, scope)
        handle = action_session.begin(
            actor=scope.actor,
            basis=scope.basis,
            operation=LlmOperation(kind="llm_call", request=observation),
        )
        try:
            result = await port.invoke(request)
        except (Exception, asyncio.CancelledError) as error:
            cancelled = isinstance(error, asyncio.CancelledError)
            try:
                action_session.finish(
                    handle,
                    status=TRACE_ACTION_CANCELLED if cancelled else TRACE_ACTION_ERROR,
                    result={
                        "kind": "llm_call",
                        "observation": "unavailable",
                        "reason": TRACE_CANCELLED_REASON if cancelled else "operation-error",
                    },
                    issues=(
                        {
                            "code": ACTION_CANCELLED_CODE if cancelled else OPERATION_ERROR,
                            "location": (),
                            "exception_kind": None,
                        },
                    ),
                )
            # Report the run error even if closing its trace fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                error.add_note("trace finish recording failed; action remains open")
            raise
        observed = _observation(result, request, observation)
        action_session.finish(
            handle, status=observed.status, result=observed.result, issues=observed.issues
        )
        return result

    def build(
        context: RunContext,
        progress: _Progress,
        calls: tuple[InferenceResult, ...],
        outcome: _Outcome,
    ) -> PairedRunAttempt:
        if progress.result is None and calls and progress.request is not None:
            observed = calls[-1]
            if (observed.call_id, observed.context) == (
                progress.request.call_id,
                progress.request.context,
            ):
                # A trace failure after dispatch must not lose the actual output/usage.
                progress.result = observed
        history = state_session.history if state_session is not None else None
        fields = _record_fields(checked, context, progress, calls, outcome)
        fields["schema_id"] = RAW_AND_STATE_RUN_RECORD_KIND
        fields["final_state"] = history.final_binding if history is not None else None
        if action_session is None:
            raise RuntimeError("attempt input preparation did not create action tracing")
        try:
            recorded_trace = action_session.seal()
        except TraceValidationError:
            # Keep an honestly open trace when an operation could not be closed.
            recorded_trace = action_session.read_trace()
        action_trace = RawAndStateTrace.model_validate(recorded_trace)
        saved_acceptance = None
        if accepted_binding is not None:
            saved_acceptance = (
                acceptance_session.recorded_acceptance
                if acceptance_session is not None and acceptance_session.recorded_acceptance is not None
                else FullAttemptAcceptance(
                    accepted_binding.bundle,
                    acceptance_session.context if acceptance_session is not None else None,
                    None,
                )
            )
        return PairedRunAttempt(
            parse_raw_and_state_record(fields),
            _attempt_artifacts(progress, calls),
            source,
            history,
            action_trace,
            saved_acceptance,
        )

    return await _run_attempt(
        checked,
        checked_environment,
        log.reserve,
        log.add,
        build,
        retry_of_run_id=retry_of_run_id,
        scenario_execution=execute,
        input_factory=inputs,
        invoke=invoke,
        validate=validate_output if accepted_binding is not None else None,
    )


def _b1_inputs(
    config: RawAndStateRunSettings, environment: AttemptEnvironment, context: RunContext,
    prepare: Callable[[InferenceRequest, tuple[AnyEvidenceRecord, ...], IncidentState | None], InferenceRequest],
) -> _AttemptInput:
    from incident_platform.experiments.runs.run_from_evidence import (
        b1_evidence_sequence,
        build_b1_request,
    )
    from incident_platform.ingestion.service import (
        EvidenceIngestionService,
        InMemoryEvidenceStore,
    )

    store = InMemoryEvidenceStore()
    def request(scope: RunContext, call_id: str) -> InferenceRequest:
        records = b1_evidence_sequence(store.accepted, context.run_id)
        return prepare(build_b1_request(
            config=config, prompt=environment.prompt, context=scope, call_id=call_id, evidence=records,
        ), records, None)

    return _AttemptInput(
        EvidenceIngestionService(store),
        request,
        lambda: frozenset(
            record.evidence_id for record in b1_evidence_sequence(store.accepted, context.run_id)
        ),
    )
