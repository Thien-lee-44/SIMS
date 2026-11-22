"""One owned adaptive planning prefix and neutral verifier tail; never imported approval."""

import asyncio
import json
import time
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.common_response import CommonRoleResponse
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.experiments.common_acceptance_record import common_acceptance_record
from incident_platform.experiments.semantic_payload import bind_semantic_payload
from incident_platform.inference.model import (
    AdapterResponse,
    InferenceRequest,
    InferenceResult,
    RunContext,
)
from incident_platform.inference.port import InMemoryCallRecorder, SizedInferenceAdapter
from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    assess_common_output,
)
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import (
    CommonSources,
    CommonVerificationClaim,
    validate_common_output,
)
from incident_platform.output.neutral_verifier import (
    NeutralVerifierProfile,
    OwnedNeutralAssessor,
    parse_verifier_result,
)
from incident_platform.output.terminal import _prepare_observed_output3
from incident_platform.persistence.adaptive_child import child_profile
from incident_platform.persistence.adaptive_records import (
    AdaptiveAcceptance,
    AdaptiveHistory,
    EpisodeObserved,
    RouteAdmitted,
    VerificationEntry,
    VerificationObserved,
    VerificationReserved,
    VerificationStarted,
    replay_adaptive,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
)
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import AcceptanceObserved, exact_bytes
from incident_platform.persistence.terminal_records import CommandAcceptance, TerminalCommandRequest
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.model import IncidentState
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    InputRef,
    RoleRef,
    StateBasis,
    TraceRecordV7,
)

if TYPE_CHECKING:
    from incident_platform.persistence.adaptive_store import AdaptiveAdmissionStore


def source_request(history: AdaptiveHistory) -> TerminalCommandRequest:
    if history.verification is None:
        raise PersistenceError("ADAPTIVE_ACCEPTANCE_REQUIRED", "original owned verification entry required")
    entry = history.verification.entry
    command = identity("adaptive-terminal", json.dumps([history.execution.owner_id, history.execution.execution_id]), 0)
    return TerminalCommandRequest.model_validate({
        "schema_id": "terminal_command_request", "schema_version": "1.0.0", "command_id": command,
        "delta_id": command, "event_id": command, "service_id": history.execution.owner_id,
        "reason": "Original owned adaptive common acceptance.", "intent": {"kind": "output3",
            "execution": {"owner_id": history.execution.owner_id, "execution_id": history.execution.execution_id,
                "config_hash": history.execution.profile_hash}, "candidate": entry.candidate,
            "context": entry.context, "source_receipt_ids": entry.source_receipt_ids}})


async def prepare_entry(store: "AdaptiveAdmissionStore", connection: AsyncConnection, history: AdaptiveHistory) -> VerificationEntry:
    if history.pending is None or history.pending.action != "a5":
        raise PersistenceError("ADAPTIVE_VERIFICATION_ROUTE", "actual a5 admission required")
    for index in range(len(history.events) - 2, -1, -1):
        observed = history.events[index].observation
        if not isinstance(observed, EpisodeObserved) or observed.outcome != "completed":
            continue
        route = history.events[index - 1].observation
        assert isinstance(route, RouteAdmitted)
        if route.action != "a4":
            continue
        prefix = replay_adaptive(history.execution, history.events[:index - 1])
        child = store._child(child_profile(prefix, route, route.source_receipt_ids))
        actual = await child._store.load(connection, observed.child_execution_id, lock=False)
        if actual.basis != history.basis or not isinstance(actual.reservation, FiveRoleCallReserved):
            raise PersistenceError("ADAPTIVE_CANDIDATE_STALE", "original planning scope is not current; never rebind")
        response = actual.response()
        if not isinstance(response, CommonRoleResponse) or response.payload is None:
            raise PersistenceError("ADAPTIVE_CANDIDATE_MISSING", "original owned planning payload required")
        assert actual.result is not None
        candidate = bind_semantic_payload(response.payload, actual.reservation.payload_scope)
        if candidate.basis.kind != "state" or candidate.basis.state != history.basis:
            raise PersistenceError("ADAPTIVE_CANDIDATE_STALE", "original candidate basis differs")
        context = CommonOutputContext.model_validate(actual.reservation.payload_scope.context.model_copy(update={
            "counts": actual.reservation.payload_scope.context.counts.model_copy(update={"agent_call_count": history.provider_calls})}))
        return VerificationEntry(kind="verification_entry", planning_child_id=observed.child_execution_id,
            planning_child_hash=observed.child_last_hash, entry=CommonAcceptanceStarted(kind="common_acceptance_started",
                planning_call_id=actual.result.result.call_id, candidate=candidate, context=context,
                source_receipt_ids=actual.reservation.source_receipt_ids, source_material="",
                prefix_hash=history.last_hash, prefix_provider_calls=history.provider_calls))
    raise PersistenceError("ADAPTIVE_CANDIDATE_MISSING", "no owned planning response exists")


async def accept(store: "AdaptiveAdmissionStore", execution_id: str) -> AdaptiveHistory:
    store.check()
    original_adapter, original_trace, original_clock = store.verifier_adapter, store.verifier_trace, store.clock
    original_profile = exact_bytes(store.profile)
    verifier_profile = NeutralVerifierProfile.model_validate(source_snapshot(store.profile.episode.verifier))
    invocation_failure: list[Exception] = []
    invocation_started = invocation_finished = False

    def guard() -> None:
        store.check()
        if (store.verifier_adapter is not original_adapter or store.verifier_trace is not original_trace
            or store.clock is not original_clock or exact_bytes(store.profile) != original_profile):
            raise PersistenceError("ADAPTIVE_INSTALLATION_DRIFT", "original verifier installation changed")

    async with write_transaction(store.sources.engine) as connection:
        history = await store._load(connection, execution_id, lock=True)
        if history.verification is None:
            raise PersistenceError("ADAPTIVE_ACCEPTANCE_REQUIRED", "route a5 before original assessment")
        if history.verification_started or history.verification_request is not None or history.completion is not None:
            raise CommitOutcomeUnknown()
        entry = history.verification.entry
        request = source_request(history)
        loaded = await load_terminal_sources(store.sources, connection, request)
        if loaded.material(request) != entry.source_material.encode():
            raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "original entry sources changed")
        await store.active(connection, history.basis)
        store.check()
        # Serialize ownership before any assessor/validator await. A losing caller
        # must not turn its reservation conflict into the winner's failed result.
        history = await store._append(connection, history, VerificationStarted(kind="verification_started"))
    observed: list[CommonAcceptanceResult] = []
    class Recorder:
        def record(self, result: CommonAcceptanceResult) -> None:
            if observed:
                raise ValueError("only one actual acceptance result")
            observed.append(result)

    async def invoke_once(selected: InferenceRequest) -> InferenceResult:
        expected = InferenceRequest.model_validate(source_snapshot(selected))
        async with write_transaction(store.sources.engine) as connection:
            current = await store._load(connection, execution_id, lock=True)
            if current.verification_request is not None or current.last_hash != history.last_hash:
                raise CommitOutcomeUnknown()
            await store.active(connection, current.basis)
            current_sources = await load_terminal_sources(store.sources, connection, request)
            if current_sources.material(request) != entry.source_material.encode():
                raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "sources changed before verifier reservation")
            reserved = await store._append(connection, current, VerificationReserved(kind="verification_reserved", request=expected))
        guard()
        recorder = InMemoryCallRecorder()
        # Native v7 parent captures routing; the verifier retains only its own
        # invocation pair in the original durable VerificationObserved record.
        trace = (
            original_trace.fresh_session()
            if isinstance(original_trace.snapshot(), TraceRecordV7)
            else original_trace
        )
        if trace.snapshot().events:
            raise PersistenceError("ADAPTIVE_VERIFIER_TRACE", "original verifier trace must be fresh")
        dispatch_failure: list[Exception | asyncio.CancelledError] = []
        expected_request = expected.model_dump_json()

        def owned_request(request: InferenceRequest) -> InferenceRequest:
            detached = InferenceRequest.model_validate(source_snapshot(request))
            if detached.model_dump_json() != expected_request:
                raise PersistenceError("ADAPTIVE_VERIFIER_REQUEST", "actual dispatch differs from original reservation")
            return detached

        class GuardedAdapter:
            @property
            def provider(self) -> str:
                guard()
                provider = original_adapter.provider
                guard()
                return provider

            def input_size(self, request: InferenceRequest) -> int:
                guard()
                detached = owned_request(request)
                size = original_adapter.input_size(detached) if isinstance(original_adapter, SizedInferenceAdapter) else detached.input_size()
                guard()
                owned_request(detached)
                return size

            async def generate(self, request: InferenceRequest) -> AdapterResponse:
                try:
                    guard()
                    owned_request(request)
                except (Exception, asyncio.CancelledError) as error:
                    dispatch_failure.append(error)
                    raise
                return await original_adapter.generate(request)

        def clock() -> datetime:
            guard()
            now = datetime.fromisoformat(original_clock())
            guard()
            return now

        guard()
        port = TracedInferencePort(GuardedAdapter(), limits=verifier_profile.limits,
            recorder=recorder, session=trace, clock=clock, monotonic=time.monotonic)

        async def retain(result: InferenceResult) -> None:
            async with write_transaction(store.sources.engine) as connection:
                current = await store._load(connection, execution_id, lock=True)
                if current.last_hash != reserved.last_hash:
                    raise PersistenceError("ADAPTIVE_VERIFIER_PROGRESS", "original verifier reservation changed")
                await store._append(connection, current, VerificationObserved(kind="verification_observed",
                    result=result, events=trace.snapshot().events))
        try:
            result = await port.invoke(expected, scope=InferenceTraceScope(
                actor=AgentActor(kind="agent", agent_id="adaptive-neutral-verifier", role=RoleRef(role_id="verification", role_version="neutral-common-verifier-r1")),
                basis=StateBasis(kind="incident_state", state=history.basis),
                request_input=AvailableInput(status="available", reference=InputRef(input_id=expected.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None))
        except (Exception, asyncio.CancelledError) as error:
            if not dispatch_failure and len(recorder.results) == 1:
                try:
                    await retain(recorder.results[0])
                except (Exception, asyncio.CancelledError):  # noqa: BLE001 - Preserve original failure/cancellation, never success.
                    error.add_note("ADAPTIVE_VERIFIER_RETENTION_UNCERTAIN")
            raise
        if dispatch_failure:
            # The generic port observed the guard wrapper, not an original provider
            # invocation. Do not retain that as actual provider usage/completion.
            raise dispatch_failure[0]
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError("ADAPTIVE_VERIFIER_RESULT", "original actual port result unavailable")
        await retain(result)
        return result

    async def invoke(selected: InferenceRequest) -> InferenceResult:
        nonlocal invocation_started, invocation_finished
        invocation_started = True
        try:
            return await invoke_once(selected)
        except Exception as error:
            # Generic common acceptance deliberately reports dependency failures.
            # Keep owned journal/dispatch failures separate from actual provider
            # results so uncertain commits cannot become definitive completion.
            invocation_failure.append(error)
            raise
        finally:
            invocation_finished = True

    assessor = OwnedNeutralAssessor(profile=verifier_profile,
        call_id=identity("adaptive-verifier", execution_id, 0), run_context=RunContext(
            run_id=history.basis.run_id, incident_id=history.basis.incident_id, trace_id=history.execution.trace_id,
            state_version=history.basis.state_version, role="verification"), candidate=entry.candidate,
        context=entry.context, invoke_owned_verifier=invoke)
    binding = CommonAcceptanceBinding(entry.context.bundle, entry.context.bundle.assessor, assessor,
        CommonSources(state_sources=loaded.reader, state_evaluation_owner=loaded.evaluations, state_context=loaded.contexts))
    result = await assess_common_output(entry.candidate, entry.context, binding=binding, recorder=Recorder(), retained_state=loaded.state)
    if invocation_failure:
        raise invocation_failure[0]
    if invocation_started and not invocation_finished:
        # A timed-out supervisor may return while its cancelled owned callback is
        # still retaining the actual observation. Never clear that pending work.
        raise CommitOutcomeUnknown()
    guard()
    async with write_transaction(store.sources.engine) as connection:
        current = await store._load(connection, execution_id, lock=True)
        await store.active(connection, current.basis)
        fresh = await load_terminal_sources(store.sources, connection, request)
        if fresh.material(request) != entry.source_material.encode():
            raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "sources changed after verifier await")
        if result.outcome in ("accepted_recommendation", "human_handoff"):
            if current.verification_request is None or current.verification_result is None:
                raise PersistenceError("ADAPTIVE_VERIFIER_MISSING", "actual original verifier tail required")
            checked = validate_common_output(entry.candidate, entry.context, sources=binding.sources, retained_state=fresh.state)
            judgments = parse_verifier_result(current.verification_request.request, current.verification_result.result, checked.claims)
            if result.verification is None or judgments != result.verification.judgments:
                raise PersistenceError("ADAPTIVE_VERIFIER_RESULT", "live acceptance differs from actual original result")
        prepared = _prepare_observed_output3(entry.candidate, fresh.state, entry.context, result,
            assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
        completed = AcceptanceObserved(kind="acceptance_observed", acceptance=CommandAcceptance.model_validate({
            "outcome": result.outcome, "observation": {"kind": "output3", "candidate": entry.candidate,
                "context": entry.context, "output": result.output,
                "judgments": () if result.verification is None else result.verification.judgments},
            "violations": [v.to_dict() for v in result.violations],
            "operator_decision_requested": result.operator_decision_requested}),
            assessment=prepared.assessment, decision=prepared.decision, final_provider_calls=current.provider_calls)
        final = await store._append(connection, current, AdaptiveAcceptance(kind="adaptive_acceptance", completed=completed, original_acceptance=common_acceptance_record(entry.context, result)))
        fresh = await load_terminal_sources(store.sources, connection, request)
        if fresh.material(request) != entry.source_material.encode():
            raise PersistenceError("ADAPTIVE_SOURCE_DRIFT", "sources changed before publication")
        store.check()
        return final


def retained_claims(history: AdaptiveHistory) -> tuple[CommonVerificationClaim, ...]:
    """Decode original material for structural consistency, never install source owners."""
    from pydantic import TypeAdapter

    from incident_platform.contracts.strict_json import strict_json_loads
    from incident_platform.output.common_validator import CommonVerificationClaim
    if history.verification is None:
        raise ValueError("original acceptance entry required")
    document = strict_json_loads(history.verification.entry.source_material)
    if not isinstance(document, dict) or not isinstance(document.get("claims"), str):
        raise TypeError("exact retained claim material required")
    return TypeAdapter(tuple[CommonVerificationClaim, ...]).validate_python(strict_json_loads(document["claims"]))


def check_retained_tail(history: AdaptiveHistory, state: IncidentState) -> None:
    """Original request/result/assessment association, not fresh semantic approval."""
    from incident_platform.output.neutral_verifier import build_verifier_request
    from incident_platform.tracing.inference import _observation, _request_observation
    from incident_platform.tracing.model import FinishedEvent, LlmOperation, LlmResult, StartedEvent
    entry, reserved, observed, completed = history.verification, history.verification_request, history.verification_result, history.completion
    if entry is None:
        return
    claims = retained_claims(history)
    if reserved is not None:
        request = reserved.request
        expected = build_verifier_request(history.execution.profile.episode.verifier, call_id=request.call_id,
            run_context=request.context, candidate=entry.entry.candidate, context=entry.entry.context, claims=claims)
        if expected.model_dump_json() != request.model_dump_json() or request.call_id != identity("adaptive-verifier", history.execution.execution_id, 0) or request.context.trace_id != history.execution.trace_id:
            raise PersistenceError("ADAPTIVE_VERIFIER_REQUEST", "retained request differs from exact original projection")
    if observed is None or reserved is None:
        return
    if len(observed.events) != 2:
        if completed is not None and completed.completed.decision is not None:
            raise PersistenceError("ADAPTIVE_VERIFIER_CAPTURE", "terminal result requires complete actual trace capture")
        return
    start, finish = observed.events
    if (not isinstance(start, StartedEvent) or not isinstance(finish, FinishedEvent)
        or not isinstance(start.details.operation, LlmOperation) or not isinstance(finish.details.result, LlmResult)
        or start.action_id != finish.action_id or start.run_id != reserved.request.context.run_id
        or start.trace_id != reserved.request.context.trace_id or start.incident_id != reserved.request.context.incident_id
        or start.basis != StateBasis(kind="incident_state", state=history.basis)
        or (finish.run_id, finish.trace_id, finish.incident_id, finish.basis, finish.actor) != (start.run_id, start.trace_id, start.incident_id, start.basis, start.actor)):
        raise PersistenceError("ADAPTIVE_VERIFIER_CAPTURE", "original verifier capture differs")
    scope = InferenceTraceScope(
        actor=AgentActor(kind="agent", agent_id="adaptive-neutral-verifier", role=RoleRef(role_id="verification", role_version="neutral-common-verifier-r1")),
        basis=StateBasis(kind="incident_state", state=history.basis),
        request_input=AvailableInput(status="available", reference=InputRef(input_id=reserved.request.call_id, representation="inference_request")),
        parent_action_id=None, retry_of_action_id=None)
    if (start.actor != scope.actor or start.details.operation.request != _request_observation(reserved.request, scope)
        or start.parent_action_id is not None or start.retry_of_action_id is not None):
        raise PersistenceError("ADAPTIVE_VERIFIER_CAPTURE", "original verifier actor/request scope differs")
    capture = _observation(observed.result, reserved.request, start.details.operation.request)
    if finish.details.result != capture.result or finish.details.status != capture.status:
        raise PersistenceError("ADAPTIVE_VERIFIER_CAPTURE", "actual verifier observation differs from trace")
    if completed is None or completed.completed.decision is None:
        return
    judgments = parse_verifier_result(reserved.request, observed.result, claims)
    observation = completed.completed.acceptance.observation
    if observation.kind != "output3" or observation.judgments != judgments:
        raise PersistenceError("ADAPTIVE_VERIFIER_JUDGMENTS", "completion differs from actual verifier judgments")
    result = completed.original_acceptance.result.restored()
    if result.verification is None or result.verification.judgments != judgments:
        raise PersistenceError("ADAPTIVE_VERIFIER_JUDGMENTS", "full original result differs from actual verifier")
    candidate = entry.entry.candidate
    # Deterministic association check of the retained result, not a new assessment.
    if result.verification.all_supported:
        outcomes = {"recommend_action": "accepted_recommendation", "human_handoff": "human_handoff", "request_information": "information_required"}
        if (result.outcome != outcomes[candidate.recommended_decision] or result.output != candidate
            or result.violations or result.operator_decision_requested != candidate.terminal.operator_decision_requested):
            raise PersistenceError("ADAPTIVE_TERMINAL_DERIVATION", "original supported-result projection differs")
    elif (result.outcome != "human_handoff" or result.output is not None
        or result.violations != result.verification.violations
        or result.operator_decision_requested != entry.entry.context.bundle.handoff_decision_requested):
        raise PersistenceError("ADAPTIVE_TERMINAL_DERIVATION", "original unsupported-result projection differs")
    command = source_request(history)
    prepared = _prepare_observed_output3(candidate, state, entry.entry.context, result,
        assessment_id=command.command_id, decision_id=command.command_id, reason=command.reason)
    if (prepared.assessment, prepared.decision) != (completed.completed.assessment, completed.completed.decision) or observation.output != result.output or completed.completed.acceptance.outcome != result.outcome:
        raise PersistenceError("ADAPTIVE_TERMINAL_DERIVATION", "terminal preparation differs from original actual result")
