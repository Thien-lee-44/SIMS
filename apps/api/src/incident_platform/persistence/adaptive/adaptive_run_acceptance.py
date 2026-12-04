"""Check the saved plan and ask the verifier to review its claims."""

import asyncio
import json
import time
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.agents.route_choices import ROUTE_PLAN, ROUTE_VERIFY
from incident_platform.agents.source_role_response import CommonRoleResponse
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.inference.model import (
    AdapterResponse,
    InferenceRequest,
    InferenceResult,
    RunContext,
)
from incident_platform.inference.port import InMemoryCallRecorder, SizedInferenceAdapter
from incident_platform.output.check_output_references import (
    CommonSources,
    CommonVerificationClaim,
    validate_common_output,
)
from incident_platform.output.final_decision import prepare_decision_from_review_result
from incident_platform.output.model import OutputKind
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    assess_common_output,
)
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.output.semantic_payload import bind_semantic_payload
from incident_platform.output.shared_verifier import (
    NeutralVerifierProfile,
    SharedClaimVerifier,
    parse_verifier_result,
)
from incident_platform.output.tool_run_acceptance import common_acceptance_record
from incident_platform.persistence.adaptive.adaptive_role_call import child_profile
from incident_platform.persistence.adaptive.adaptive_run_records import (
    EPISODE_COMPLETED,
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
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_REQUEST,
    CommandAcceptance,
    DecisionCommandRequest,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.errors import (
    ADAPTIVE_INSTALLATION_DRIFT,
    ADAPTIVE_SOURCE_DRIFT,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.roles.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
)
from incident_platform.persistence.roles.role_execution_records import (
    AcceptanceObserved,
    role_record_id,
)
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.model import IncidentState
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    InputRef,
    RoleRef,
    StateBasis,
)

if TYPE_CHECKING:
    from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore


def _verifier_call_id(execution_id: str) -> str:
    return role_record_id("adaptive-verifier", execution_id, 0)


def source_request(history: AdaptiveHistory) -> DecisionCommandRequest:
    if history.verification is None:
        raise PersistenceError("ADAPTIVE_ACCEPTANCE_REQUIRED", "The original verification entry is required.")
    entry = history.verification.entry
    command = role_record_id("adaptive-decision", json.dumps([history.execution.service_id, history.execution.execution_id]), 0)
    return DecisionCommandRequest.model_validate({
        "schema_id": DECISION_REQUEST, "command_id": command,
        "delta_id": command, "event_id": command, "service_id": history.execution.service_id,
        "reason": "The original adaptive run output check.", "intent": {"kind": OutputKind.WITH_CONTEXT,
            "execution": {"service_id": history.execution.service_id, "execution_id": history.execution.execution_id,
                "config_hash": history.execution.profile_hash}, "candidate": entry.candidate,
            "context": entry.context, "source_receipt_ids": entry.source_receipt_ids}})


async def prepare_entry(store: "AdaptiveAdmissionStore", connection: AsyncConnection, history: AdaptiveHistory) -> VerificationEntry:
    if history.step_to_finish is None or history.step_to_finish.action != ROUTE_VERIFY:
        raise PersistenceError("ADAPTIVE_VERIFICATION_ROUTE", "actual a5 admission required")
    for index in range(len(history.events) - 2, -1, -1):
        observed = history.events[index].observation
        if not isinstance(observed, EpisodeObserved) or observed.outcome != EPISODE_COMPLETED:
            continue
        route = history.events[index - 1].observation
        assert isinstance(route, RouteAdmitted)
        if route.action != ROUTE_PLAN:
            continue
        prefix = replay_adaptive(history.execution, history.events[:index - 1])
        child = store._child(child_profile(prefix, route, route.source_receipt_ids))
        actual = await child._store.load(connection, observed.child_execution_id, lock=False)
        if actual.basis != history.basis or not isinstance(actual.reservation, FiveRoleCallReserved):
            raise PersistenceError("ADAPTIVE_CANDIDATE_STALE", "original planning scope is not current; never rebind")
        response = actual.response()
        if not isinstance(response, CommonRoleResponse) or response.payload is None:
            raise PersistenceError("ADAPTIVE_CANDIDATE_MISSING", "The check needs the saved planning output.")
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
    raise PersistenceError("ADAPTIVE_CANDIDATE_MISSING", "The saved planning reply is missing.")


async def accept(store: "AdaptiveAdmissionStore", execution_id: str) -> AdaptiveHistory:
    store.check()
    original_adapter, original_trace, original_clock = store.verifier_adapter, store.verifier_trace, store.clock
    original_profile = write_model_json(store.profile)
    verifier_profile = NeutralVerifierProfile.model_validate(copy_source_values(store.profile.episode.verifier))
    invocation_failure: list[Exception] = []
    invocation_started = invocation_finished = False

    def guard() -> None:
        store.check()
        if (store.verifier_adapter is not original_adapter or store.verifier_trace is not original_trace
            or store.clock is not original_clock or write_model_json(store.profile) != original_profile):
            raise PersistenceError(ADAPTIVE_INSTALLATION_DRIFT, "original verifier installation changed")

    async with write_transaction(store.sources.engine) as connection:
        history = await store._load(connection, execution_id, lock=True)
        if history.verification is None:
            raise PersistenceError("ADAPTIVE_ACCEPTANCE_REQUIRED", "route a5 before original assessment")
        if history.verification_started or history.verification_request is not None or history.completion is not None:
            raise CommitOutcomeUnknown()
        entry = history.verification.entry
        request = source_request(history)
        loaded = await load_decision_sources(store.sources, connection, request)
        if loaded.material(request) != entry.source_material.encode():
            raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "original entry sources changed")
        await store.active(connection, history.basis)
        store.check()
        # Lock the run entry before waiting for either output check. A losing caller
        # must not turn its reservation conflict into the winner's failed result.
        history = await store._append(connection, history, VerificationStarted(kind="verification_started"))
    observed: list[CommonAcceptanceResult] = []
    class Recorder:
        def record(self, result: CommonAcceptanceResult) -> None:
            if observed:
                raise ValueError("only one actual acceptance result")
            observed.append(result)

    async def invoke_once(selected: InferenceRequest) -> InferenceResult:
        expected = InferenceRequest.model_validate(copy_source_values(selected))
        async with write_transaction(store.sources.engine) as connection:
            current = await store._load(connection, execution_id, lock=True)
            if current.verification_request is not None or current.last_hash != history.last_hash:
                raise CommitOutcomeUnknown()
            await store.active(connection, current.basis)
            current_sources = await load_decision_sources(store.sources, connection, request)
            if current_sources.material(request) != entry.source_material.encode():
                raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "sources changed before verifier reservation")
            reserved = await store._append(connection, current, VerificationReserved(kind="verification_reserved", request=expected))
        guard()
        recorder = InMemoryCallRecorder()
        trace = original_trace
        if trace.read_trace().events:
            raise PersistenceError("ADAPTIVE_VERIFIER_TRACE", "the verifier trace must start without events")
        dispatch_failure: list[Exception | asyncio.CancelledError] = []
        expected_request = expected.model_dump_json()

        def check_reserved_request(request: InferenceRequest) -> InferenceRequest:
            detached = InferenceRequest.model_validate(copy_source_values(request))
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
                detached = check_reserved_request(request)
                size = original_adapter.input_size(detached) if isinstance(original_adapter, SizedInferenceAdapter) else detached.input_size()
                guard()
                check_reserved_request(detached)
                return size

            async def generate(self, request: InferenceRequest) -> AdapterResponse:
                try:
                    guard()
                    check_reserved_request(request)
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

        async def save_verifier_result(result: InferenceResult) -> None:
            async with write_transaction(store.sources.engine) as connection:
                current = await store._load(connection, execution_id, lock=True)
                if current.last_hash != reserved.last_hash:
                    raise PersistenceError("ADAPTIVE_VERIFIER_PROGRESS", "original verifier reservation changed")
                await store._append(connection, current, VerificationObserved(kind="verification_observed",
                    result=result, events=trace.read_trace().events))
        try:
            result = await port.invoke(expected, scope=InferenceTraceScope(
                actor=AgentActor(kind="agent", agent_id="adaptive-neutral-verifier", role=RoleRef(role_id=ROLE_VERIFICATION, role_version="check_source_claims")),
                basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=history.basis),
                request_input=AvailableInput(status="available", reference=InputRef(input_id=expected.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None))
        except (Exception, asyncio.CancelledError) as error:
            if not dispatch_failure and len(recorder.results) == 1:
                try:
                    await save_verifier_result(recorder.results[0])
                # Report the first error or cancellation if saving its result fails.
                except (Exception, asyncio.CancelledError):  # noqa: BLE001
                    error.add_note("ADAPTIVE_VERIFIER_RETENTION_UNCERTAIN")
            raise
        if dispatch_failure:
            # The generic port observed the guard wrapper, not an original provider
            # invocation. Do not keep that as actual provider usage/completion.
            raise dispatch_failure[0]
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError("ADAPTIVE_VERIFIER_RESULT", "original actual port result unavailable")
        await save_verifier_result(result)
        return result

    async def invoke(selected: InferenceRequest) -> InferenceResult:
        nonlocal invocation_started, invocation_finished
        invocation_started = True
        try:
            return await invoke_once(selected)
        except Exception as error:
            # Generic common acceptance deliberately reports dependency failures.
            # Keep store and dispatch failures separate from model provider
            # results so uncertain commits cannot become definitive completion.
            invocation_failure.append(error)
            raise
        finally:
            invocation_finished = True

    assessor = SharedClaimVerifier(profile=verifier_profile,
        call_id=_verifier_call_id(execution_id), run_context=RunContext(
            run_id=history.basis.run_id, incident_id=history.basis.incident_id, trace_id=history.execution.trace_id,
            state_version=history.basis.state_version, role=ROLE_VERIFICATION), candidate=entry.candidate,
        context=entry.context, call_installed_verifier=invoke)
    binding = CommonAcceptanceBinding(entry.context.bundle, entry.context.bundle.assessor, assessor,
        CommonSources(state_sources=loaded.reader, state_evaluation_reader=loaded.evaluations, state_context=loaded.contexts))
    result = await assess_common_output(entry.candidate, entry.context, binding=binding, recorder=Recorder(), saved_state=loaded.state)
    if invocation_failure:
        raise invocation_failure[0]
    if invocation_started and not invocation_finished:
        # The supervisor can time out while the cancelled callback still saves the result.
        # Keep the reservation until the save result is known.
        raise CommitOutcomeUnknown()
    guard()
    async with write_transaction(store.sources.engine) as connection:
        current = await store._load(connection, execution_id, lock=True)
        await store.active(connection, current.basis)
        checked_sources = await load_decision_sources(store.sources, connection, request)
        if checked_sources.material(request) != entry.source_material.encode():
            raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "sources changed after verifier await")
        if result.outcome in (ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF):
            if current.verification_request is None or current.verification_result is None:
                raise PersistenceError("ADAPTIVE_VERIFIER_MISSING", "actual original verifier tail required")
            checked = validate_common_output(entry.candidate, entry.context, sources=binding.sources, saved_state=checked_sources.state)
            checks = parse_verifier_result(current.verification_request.request, current.verification_result.result, checked.claims)
            if result.verification is None or checks != result.verification.claim_checks:
                raise PersistenceError("ADAPTIVE_VERIFIER_RESULT", "acceptance differs from the saved result of the check")
        prepared = prepare_decision_from_review_result(entry.candidate, checked_sources.state, entry.context, result,
            assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
        completed = AcceptanceObserved(kind="acceptance_observed", acceptance=CommandAcceptance.model_validate({
            "outcome": result.outcome, "observation": {"kind": OutputKind.WITH_CONTEXT, "candidate": entry.candidate,
                "context": entry.context, "output": result.output,
                "claim_checks": () if result.verification is None else result.verification.claim_checks},
            "violations": [v.to_dict() for v in result.violations],
            "operator_decision_requested": result.operator_decision_requested}),
            assessment=prepared.assessment, decision=prepared.decision, final_provider_calls=current.provider_calls)
        final = await store._append(connection, current, AdaptiveAcceptance(kind="adaptive_acceptance", completed=completed, original_acceptance=common_acceptance_record(entry.context, result)))
        checked_sources = await load_decision_sources(store.sources, connection, request)
        if checked_sources.material(request) != entry.source_material.encode():
            raise PersistenceError(ADAPTIVE_SOURCE_DRIFT, "sources changed before publication")
        store.check()
        return final


def read_saved_claims(history: AdaptiveHistory) -> tuple[CommonVerificationClaim, ...]:
    """Check the structure of the original material without starting source readers."""
    from pydantic import TypeAdapter

    from incident_platform.contracts.strict_json import strict_json_loads
    from incident_platform.output.check_output_references import CommonVerificationClaim
    if history.verification is None:
        raise ValueError("original acceptance entry required")
    document = strict_json_loads(history.verification.entry.source_material)
    if not isinstance(document, dict) or not isinstance(document.get("claims"), str):
        raise TypeError("exact saved claim material required")
    return TypeAdapter(tuple[CommonVerificationClaim, ...]).validate_python(strict_json_loads(document["claims"]))


def check_saved_verification(history: AdaptiveHistory, state: IncidentState) -> None:
    """Read the saved request, result and assessment together."""
    from incident_platform.output.shared_verifier import build_verifier_request
    from incident_platform.tracing.inference import _observation, _request_observation
    from incident_platform.tracing.model import FinishedEvent, LlmOperation, LlmResult, StartedEvent
    entry, reserved, observed, completed = history.verification, history.verification_request, history.verification_result, history.completion
    if entry is None:
        return
    claims = read_saved_claims(history)
    if reserved is not None:
        request = reserved.request
        expected = build_verifier_request(history.execution.profile.episode.verifier, call_id=request.call_id,
            run_context=request.context, candidate=entry.entry.candidate, context=entry.entry.context, claims=claims)
        if expected.model_dump_json() != request.model_dump_json() or request.call_id != _verifier_call_id(history.execution.execution_id) or request.context.trace_id != history.execution.trace_id:
            raise PersistenceError("ADAPTIVE_VERIFIER_REQUEST", "saved request differs from original request fields")
    if observed is None or reserved is None:
        return
    if len(observed.events) != 2:
        if completed is not None and completed.completed.decision is not None:
            raise PersistenceError("VERIFIER_TRACE_MISMATCH", "the final result needs a complete trace")
        return
    start, finish = observed.events
    if (not isinstance(start, StartedEvent) or not isinstance(finish, FinishedEvent)
        or not isinstance(start.details.operation, LlmOperation) or not isinstance(finish.details.result, LlmResult)
        or start.action_id != finish.action_id or start.run_id != reserved.request.context.run_id
        or start.trace_id != reserved.request.context.trace_id or start.incident_id != reserved.request.context.incident_id
        or start.basis != StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=history.basis)
        or (finish.run_id, finish.trace_id, finish.incident_id, finish.basis, finish.actor) != (start.run_id, start.trace_id, start.incident_id, start.basis, start.actor)):
        raise PersistenceError("VERIFIER_TRACE_MISMATCH", "the verifier trace differs from the saved result")
    scope = InferenceTraceScope(
        actor=AgentActor(kind="agent", agent_id="adaptive-neutral-verifier", role=RoleRef(role_id=ROLE_VERIFICATION, role_version="check_source_claims")),
        basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=history.basis),
        request_input=AvailableInput(status="available", reference=InputRef(input_id=reserved.request.call_id, representation="inference_request")),
        parent_action_id=None, retry_of_action_id=None)
    if (start.actor != scope.actor or start.details.operation.request != _request_observation(reserved.request, scope)
        or start.parent_action_id is not None or start.retry_of_action_id is not None):
        raise PersistenceError("VERIFIER_TRACE_MISMATCH", "the trace does not match the saved verifier request or role")
    observation = _observation(observed.result, reserved.request, start.details.operation.request)
    if finish.details.result != observation.result or finish.details.status != observation.status:
        raise PersistenceError("VERIFIER_TRACE_MISMATCH", "the trace does not match the saved verifier reply")
    if completed is None or completed.completed.decision is None:
        return
    checks = parse_verifier_result(reserved.request, observed.result, claims)
    saved_observation = completed.completed.acceptance.observation
    if saved_observation.kind != OutputKind.WITH_CONTEXT or saved_observation.claim_checks != checks:
        raise PersistenceError("ADAPTIVE_VERIFIER_CLAIM_CHECKS", "The completion differs from the original verifier checks.")
    result = completed.original_acceptance.result.restored()
    if result.verification is None or result.verification.claim_checks != checks:
        raise PersistenceError("ADAPTIVE_VERIFIER_CLAIM_CHECKS", "full original result differs from actual verifier")
    candidate = entry.entry.candidate
    # Check which source the saved result refers to.
    if result.verification.all_supported:
        outcomes = {"recommend_action": ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF: HUMAN_HANDOFF, "request_information": INFORMATION_REQUIRED}
        if (result.outcome != outcomes[candidate.recommended_decision] or result.output != candidate
            or result.violations or result.operator_decision_requested != candidate.outcome.operator_decision_requested):
            raise PersistenceError("ADAPTIVE_DECISION_MISMATCH", "the saved result with supported claims is different")
    elif (result.outcome != HUMAN_HANDOFF or result.output is not None
        or result.violations != result.verification.violations
        or result.operator_decision_requested != entry.entry.context.bundle.handoff_decision_requested):
        raise PersistenceError("ADAPTIVE_DECISION_MISMATCH", "the saved result with unsupported claims is different")
    command = source_request(history)
    prepared = prepare_decision_from_review_result(candidate, state, entry.entry.context, result,
        assessment_id=command.command_id, decision_id=command.command_id, reason=command.reason)
    if (prepared.assessment, prepared.decision) != (completed.completed.assessment, completed.completed.decision) or saved_observation.output != result.output or completed.completed.acceptance.outcome != result.outcome:
        raise PersistenceError("ADAPTIVE_DECISION_MISMATCH", "final preparation differs from original actual result")
