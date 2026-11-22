"""B1/B2 flag over the existing attempt lifecycle; no separate scorer or live provider."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime

from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.b2 import B2StateHistory, B2StateSession
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.batch import (
    BatchPreflightError,
    _check_environment,
    _InMemoryAttemptLog,
)
from incident_platform.experiments.full_acceptance import (
    FullAcceptanceBinding,
    FullAttemptAcceptance,
    OutputAcceptanceSession,
)
from incident_platform.experiments.identities import _scenario_snapshot
from incident_platform.experiments.paired_identities import verify_identities_v3
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    ExperimentConfigV3,
    RunRecordV3,
    dump_experiment_config_v3,
    dump_run_record_v3,
    parse_experiment_config_v3,
    parse_run_record_v3,
)
from incident_platform.experiments.runner import (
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
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.inference.model import InferenceRequest, InferenceResult, Message, RunContext
from incident_platform.inference.port import InferencePort, InMemoryCallRecorder
from incident_platform.output.policy import ACCEPTANCE_POLICY_ID
from incident_platform.persistence import PostgresStore
from incident_platform.scenario.catalog import select_catalog_release
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import ScenarioRunRecord, _run_prepared_scenario
from incident_platform.scenario.scheduler import EvidenceSink, ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.state.model import IncidentState
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    ConfigRefV3,
    InputRef,
    LlmOperation,
    RawEvidenceBasis,
    StateBasis,
    TraceLimits,
    TraceRecordV3,
)
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class AttemptResultV3:
    record: RunRecordV3
    artifacts: AttemptArtifacts
    planned_scenario: ScenarioDefinition
    state_history: B2StateHistory | None
    action_trace: TraceRecordV3
    acceptance: FullAttemptAcceptance | None = None


class InMemoryAttemptLogV3(_InMemoryAttemptLog[AttemptResultV3]):
    """Every started attempt and its collision-safe reservations, shared with B1 policy."""


def _retry_preflight(
    config: ExperimentConfigV3,
    log: InMemoryAttemptLogV3,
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
        record = parse_run_record_v3(dump_run_record_v3(attempt.record))
        retained = _scenario_snapshot(attempt.planned_scenario)
        if retained != source or attempt.action_trace.limits != trace_limits:
            raise BatchPreflightError("retry changed its retained source or capture limits")
        request = attempt.artifacts.reasoning_input
        if request is not None and request.messages[0].content != prompt_text:
            raise BatchPreflightError("retry changed its retained prompt text")
        if (
            record.config_hash != config.config_hash
            or record.shared_factors_fingerprint != config.shared_factors_fingerprint
            or (record.suite_id, record.batch_id) != (config.suite_id, config.batch_id)
        ):
            raise BatchPreflightError("retry differs from its retained frozen configuration")
    if prior[-1].record.failure_class not in policy.retry_on or len(prior) >= policy.max_attempts:
        raise BatchPreflightError("retry is outside the frozen retry policy")


async def run_attempt_v3(
    config: ExperimentConfigV3,
    environment: AttemptEnvironment,
    log: InMemoryAttemptLogV3,
    *,
    trace_limits: TraceLimits,
    retry_of_run_id: str | None = None,
    b2_store: PostgresStore | None = None,
    acceptance: FullAcceptanceBinding | None = None,
) -> AttemptResultV3:
    """Resolve and verify planned sources before IDs, ingestion or inference effects.

    This adapter supplies State-bound reasoning and retained action observations.
    The optional pinned output2 gate adds independent one-shot acceptance; tool
    workflows and durable acceptance companions remain separate integrations.
    """
    checked = parse_experiment_config_v3(dump_experiment_config_v3(config))
    accepted_binding = acceptance.snapshot(checked) if acceptance is not None else None
    if accepted_binding is None and checked.common_factors.validator.identity == ACCEPTANCE_POLICY_ID:
        raise BatchPreflightError("full acceptance configuration requires its installed binding")
    scenario = checked.scenario
    (seed,) = select_catalog_release(
        environment.catalog, ((scenario.scenario_id, scenario.scenario_version),)
    )
    source = _scenario_snapshot(
        generate_variant(snapshot_scenario_base(seed.base), scenario.evidence_variant).instance
    )
    verify_identities_v3(checked, source, replay_origin=environment.replay_origin)
    prompt = B1Prompt.model_validate(environment.prompt)
    if prompt.prompt != checked.configuration_specific.prompt:
        raise BatchPreflightError("prompt differs from the frozen configuration")
    frozen = replace(
        environment,
        prompt=prompt,
        replay_origin=datetime.fromisoformat(checked.common_factors.replay.replay_origin),
    )
    _check_environment(checked, frozen, frozen.port_factory(InMemoryCallRecorder()))
    limits = TraceLimits.model_validate(trace_limits)
    _retry_preflight(checked, log, retry_of_run_id, source, prompt.system_text, limits)
    loaded = LoadedScenario(
        ScenarioRunContext(
            source.scenario_id,
            source.scenario_version,
            source.scenario_instance_id,
            source.evidence_variant,
            seed.path,
        ),
        source.events,
    )
    state_session: B2StateSession | DurableB2StateSession | None = None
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
            StateBasis(kind="incident_state", state=bind_incident_state(state))
            if state is not None else RawEvidenceBasis(
                kind="raw_evidence", state_version=None, input=AvailableInput(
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
            TraceRecordV3(
                schema_id="trace_record",
                schema_version="3.0.0",
                run_id=context.run_id,
                trace_id=context.trace_id,
                incident_id=context.incident_id,
                config=ConfigRefV3.model_validate(
                    {
                        "schema_id": "experiment_config",
                        "schema_version": "3.0.0",
                        "config_id": checked.config_id,
                        "config_hash": checked.config_hash,
                    }
                ),
                retry_of_run_id=retry_of_run_id,
                capture_status="open",
                limits=limits,
                events=(),
            ),
            new_id=frozen.new_id,
            clock=frozen.clock,
            monotonic=frozen.monotonic,
        )
        specific = checked.configuration_specific
        if not isinstance(specific, B2ConfigurationSpecific):
            # Returning the default B1 path is handled by the shared factory below.
            return _b1_inputs(checked, frozen, context, prepare_output)
        initial = specific.initial_state_declarations.build(context.run_id, context.incident_id)
        actor = DeltaActor(kind="service", actor_id="b2-state-builder", role=None)
        local: B2StateSession | DurableB2StateSession
        if b2_store is None:
            local = B2StateSession(
                initial, actor=actor, new_delta_id=frozen.new_id,
                created_at=lambda: frozen.clock().isoformat(), trace=action_session,
            )
        else:
            local = DurableB2StateSession(
                initial, store=b2_store, actor=actor, new_id=frozen.new_id,
                created_at=lambda: frozen.clock().isoformat(), trace=action_session,
            )
        state_session = local

        def request(scope: RunContext, call_id: str) -> InferenceRequest:
            inference = checked.common_factors.inference
            state = local.current_state
            result = InferenceRequest(
                call_id=call_id,
                context=scope.model_copy(update={"state_version": state.state_version}),
                model=checked.common_factors.model,
                settings=inference.settings.model_copy(
                    update={"seed": checked.randomness.requested_seed}
                ),
                prompt=prompt.prompt,
                messages=(
                    Message(role="system", content=prompt.system_text),
                    Message(
                        role="user",
                        content=json.dumps(
                            local.reasoning_input(),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    ),
                ),
                allowed_tools=(),
                timeout_ms=inference.timeout_ms,
            )
            return prepare_output(result, local.history.canonical_evidence_records, state)

        return _AttemptInput(
            local,
            request,
            lambda: frozenset(ref.evidence_id for ref in local.current_state.evidence_refs),
        )

    async def execute(sink: EvidenceSink, context: RunContext) -> ScenarioRunRecord:
        if isinstance(sink, DurableB2StateSession):
            # Storage effects begin only after the shared lifecycle reserves the
            # attempt. B1 never constructs or initializes a durable State session.
            await sink.initialize()
        return await _run_prepared_scenario(
            loaded,
            sink,
            ReplayConfig(frozen.replay_origin, "unpaced"),
            clock=frozen.clock,
            monotonic=frozen.monotonic,
            new_run_id=lambda: context.run_id,
        )

    async def invoke(port: InferencePort, request: InferenceRequest) -> InferenceResult:
        if action_session is None:
            raise RuntimeError("attempt input preparation did not create action tracing")
        basis = (
            StateBasis(
                kind="incident_state", state=bind_incident_state(state_session.current_state)
            )
            if state_session is not None
            else RawEvidenceBasis(
                kind="raw_evidence",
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
                    status="cancelled" if cancelled else "error",
                    result={
                        "kind": "llm_call",
                        "observation": "unavailable",
                        "reason": "cancelled" if cancelled else "operation-error",
                    },
                    diagnostics=(
                        {
                            "code": "CANCELLED" if cancelled else "OPERATION_ERROR",
                            "location": (),
                            "exception_kind": None,
                        },
                    ),
                )
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - original error wins
                error.add_note("trace finish recording failed; action remains open")
            raise
        observed = _observation(result, request, observation)
        action_session.finish(
            handle, status=observed.status, result=observed.result, diagnostics=observed.diagnostics
        )
        return result

    def build(
        context: RunContext,
        progress: _Progress,
        calls: tuple[InferenceResult, ...],
        outcome: _Outcome,
    ) -> AttemptResultV3:
        if progress.result is None and calls and progress.request is not None:
            observed = calls[-1]
            if (observed.call_id, observed.context) == (
                progress.request.call_id,
                progress.request.context,
            ):
                # A trace failure after dispatch must not lose the actual output/usage.
                progress.result = observed
        history = state_session.history if state_session is not None else None
        fields = _record_fields(checked, context, progress, calls, outcome, schema_version="3.0.0")
        fields["final_state"] = history.final_binding if history is not None else None
        if action_session is None:
            raise RuntimeError("attempt input preparation did not create action tracing")
        try:
            captured = action_session.seal()
        except TraceValidationError:
            # Preserve an honestly open trace when an operation could not be closed.
            captured = action_session.snapshot()
        action_trace = TraceRecordV3.model_validate(captured)
        retained_acceptance = None
        if accepted_binding is not None:
            retained_acceptance = (
                acceptance_session.retained
                if acceptance_session is not None and acceptance_session.retained is not None
                else FullAttemptAcceptance(
                    accepted_binding.bundle,
                    acceptance_session.context if acceptance_session is not None else None,
                    None,
                )
            )
        return AttemptResultV3(
            parse_run_record_v3(fields),
            _attempt_artifacts(progress, calls),
            source,
            history,
            action_trace,
            retained_acceptance,
        )

    return await _run_attempt(
        checked,
        frozen,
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
    config: ExperimentConfigV3, environment: AttemptEnvironment, context: RunContext,
    prepare: Callable[[InferenceRequest, tuple[AnyEvidenceRecord, ...], IncidentState | None], InferenceRequest],
) -> _AttemptInput:
    from incident_platform.experiments.b1 import b1_evidence_sequence, build_b1_request
    from incident_platform.ingestion.service import (
        EvidenceIngestionService,
        InMemoryEvidenceCanonicalStore,
    )

    store = InMemoryEvidenceCanonicalStore()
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
