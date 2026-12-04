"""Run the five roles in order and save their tool calls and checks."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.fixed_schedule import drive_fixed_roles
from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
    RoleId,
)
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.source_role_response import (
    CommonRoleResponse,
    load_source_role_response,
)
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.verification_source_choices import (
    VerificationSourceReply,
    load_verification_source_reply,
)
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.reply_check_codes import VERIFIER_CLAIMS_MISMATCH
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.inference.model import (
    CALL_COMPLETED,
    InferenceRequest,
    InferenceResult,
    Message,
)
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.check_output_references import CommonSources, CommonVerificationClaim
from incident_platform.output.final_decision import prepare_decision_from_review_result
from incident_platform.output.model import OutputKind
from incident_platform.output.payload_scope import check_payload_scope
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonAssessor,
    _claim_material,
    assess_common_output,
)
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.output.semantic_payload import PayloadScope, bind_semantic_payload
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_REQUEST,
    CommandAcceptance,
    DecisionCommandRequest,
)
from incident_platform.persistence.decisions.final_decision_sources import load_decision_sources
from incident_platform.persistence.errors import (
    FIXED_ROLE_CALL_INCOMPLETE,
    SAVED_PLANNING_INPUT_REQUIRED,
    PersistenceError,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
    FiveRoleExecution,
    FiveRoleProfile,
)
from incident_platform.persistence.roles.role_execution_records import (
    AcceptanceObserved,
    role_record_id,
)
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_producer import (
    RoleEpisodeRunner,
    RoleRequestSettings,
    RoleSourceSelectionFactory,
)
from incident_platform.persistence.roles.role_tool_records import tool_roles
from incident_platform.persistence.roles.role_tool_store import FiveRoleStore, RoleToolStore
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralRoleExecution,
    NeutralRoleProfile,
)
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.binding import bind_incident_state
from incident_platform.tools.checked_state_sources import SourceMaterial
from incident_platform.tracing.session import TraceSession


def common_source_request(history: ToolEpisodeHistory) -> DecisionCommandRequest:
    entry = history.acceptance
    if entry is None or not isinstance(history.execution, (FiveRoleExecution, NeutralRoleExecution)):
        raise PersistenceError("SAVED_OUTPUT_REVIEW_REQUIRED", "The original output review is required.")
    execution = history.execution
    command_id = role_record_id("fixed-role-decision", json.dumps([execution.service_id, execution.execution_id], separators=(",", ":")), 0)
    return DecisionCommandRequest.model_validate({
        "schema_id": DECISION_REQUEST,
        "command_id": command_id, "delta_id": command_id,
        "event_id": command_id, "service_id": execution.service_id,
        "reason": "The original fixed five-role output check.",
        "intent": {"kind": OutputKind.WITH_CONTEXT, "execution": {"service_id": execution.service_id,
            "execution_id": execution.execution_id, "config_hash": execution.profile_hash},
            "candidate": entry.candidate, "context": entry.context,
            "source_receipt_ids": entry.source_receipt_ids},
    })


def _build_fixed_scope(history: ToolEpisodeHistory, session: RoleStateSession,
           material: SourceMaterial, *,
           can_cite_evidence: Callable[[AnyEvidenceRecord], bool] | None = None) -> PayloadScope:
    profile = history.execution.profile
    if not isinstance(profile, (FiveRoleProfile, NeutralRoleProfile)):
        raise PersistenceError("FIXED_ROLE_SETTINGS_MISMATCH", "exact installed full role profile required")
    state = session.current_state
    ctx = CommonOutputContext.model_validate({
        "schema_id": "output_context",
        "run_id": state.run_id, "incident_id": state.incident_id,
        "basis": {"kind": "state", "state": bind_incident_state(state)},
        "evidence_sources": [{"run_id": ref.run_id, "evidence_id": ref.evidence_id,
            "schema_id": session.stored_evidence[(ref.run_id, ref.evidence_id)].schema_id}
            for ref in state.evidence_refs
            if can_cite_evidence is None or can_cite_evidence(session.stored_evidence[(ref.run_id, ref.evidence_id)])],
        "sop_evaluations": material.selection.evaluations,
        "dt_contexts": material.selection.contexts,
        "counts": {"agent_call_count": history.provider_calls,
            "retrieval_count": state.routing_metadata.retrieval_count,
            "replan_count": state.routing_metadata.replan_count},
        "bundle": profile.acceptance,
    })
    if history.acceptance is not None and write_model_json(ctx) != write_model_json(history.acceptance.context):
        raise PersistenceError("VERIFIER_REVIEW_CONTEXT_CHANGED", "verifier must use exact original acceptance entry")
    return check_payload_scope(ctx, CommonSources(state_sources=session.source_reader,
        state_evaluation_reader=session.evaluation_reader, state_context=session.context_service), state)



def _verification_messages(history: ToolEpisodeHistory) -> tuple[Message, ...]:
    if history.acceptance is None:
        return ()
    entry = history.acceptance
    return (Message(role="user", content=json.dumps({
        "acceptance_candidate": entry.candidate.model_dump(mode="json"),
        "acceptance_context": entry.context.model_dump(mode="json"),
        "verification_material": json.loads(entry.source_material),
    }, sort_keys=True)),)



def fixed_role_request_settings(
    roles: tuple[RoleDefinition, ...], *,
    prepare_request: Callable[[ToolEpisodeHistory, InferenceRequest], InferenceRequest] | None = None,
    can_cite_evidence: Callable[[AnyEvidenceRecord], bool] | None = None,
    select_verifier_sources: bool = False,
) -> RoleRequestSettings:
    return RoleRequestSettings(
        roles, tool_roles(), ROLE_SET, CommonRoleResponse,
        frozenset({ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING, ROLE_VERIFICATION}),
        build_scope=partial(_build_fixed_scope, can_cite_evidence=can_cite_evidence),
        extra_messages=_verification_messages,
        prepare_request=prepare_request,
        verification_response_model=VerificationSourceReply if select_verifier_sources else None,
    )


class VerificationCalls(Protocol):
    def _check(self) -> None: ...
    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory: ...
    async def invoke(self, execution_id: str) -> InferenceResult: ...


class FixedRoleActions(VerificationCalls, Protocol):
    async def inspect(self, execution_id: str) -> ToolEpisodeHistory: ...
    async def execute_tool(self, execution_id: str, call_id: str) -> object: ...
    async def commit_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory: ...
    async def refresh(self, execution_id: str, call_id: str) -> ToolEpisodeHistory: ...
    async def consume(self, execution_id: str, call_id: str, command_id: str) -> ToolEpisodeHistory: ...
    async def accept(self, execution_id: str) -> AcceptanceObserved: ...


async def run_fixed_roles(actions: FixedRoleActions, execution_id: str) -> ToolEpisodeHistory:
    """Start one new fixed-role attempt."""
    original = await actions.inspect(execution_id)
    if original.events:
        raise PersistenceError("FIXED_ROLE_RUN_ALREADY_STARTED", "Check the saved attempt and resolve its status.")

    async def stage(role: RoleId) -> None:
        if role == ROLE_VERIFICATION:
            await actions.accept(execution_id)
            return
        await actions.admit_next(execution_id)
        while True:
            result = await actions.invoke(execution_id)
            if result.status != CALL_COMPLETED:
                raise PersistenceError(FIXED_ROLE_CALL_INCOMPLETE, "actual role call did not complete")
            if result.tool_requests:
                await actions.execute_tool(execution_id, result.call_id)
                await actions.commit_tool(execution_id, result.call_id)
                await actions.refresh(execution_id, result.call_id)
            else:
                await actions.consume(execution_id, result.call_id,
                    role_record_id("role-response", json.dumps([execution_id, result.call_id], separators=(",", ":")), 0))
                break

    await drive_fixed_roles(stage)
    return await actions.inspect(execution_id)




class FixedRoleRun(RoleEpisodeRunner):
    """Run and verify the installed five-role plan."""

    def __init__(
        self, sources: SourceObservationStore, *, service_id: str, profile: FiveRoleProfile | NeutralRoleProfile,
        adapter: InferenceAdapter, new_call_id: Callable[[], str], clock: Callable[[], str],
        source_factory: RoleSourceSelectionFactory, trace: TraceSession, store_type: type[RoleToolStore],
        request_settings: RoleRequestSettings,
        make_assessor: Callable[[VerificationCalls, str, CommonAcceptanceStarted], CommonAssessor],
        verification_calls: VerificationCalls | None = None,
        before_completion: Callable[[str], None] | None = None,
        finish_role: Callable[[], None] | None = None,
        save_result: Callable[[AcceptanceObserved, CommonAcceptanceStarted, CommonAcceptanceResult],
                              AcceptanceObserved] | None = None,
        publish_history: Callable[[ToolEpisodeHistory], Awaitable[None]] | None = None,
        restore_trace: Callable[[ToolEpisodeHistory], None] | None = None,
        include_prior_receipts: Callable[
            [AsyncConnection, ToolEpisodeHistory, tuple[str, ...]], Awaitable[tuple[str, ...]]
        ] | None = None,
    ) -> None:
        super().__init__(
            sources, service_id=service_id, profile=profile, adapter=adapter, new_call_id=new_call_id,
            clock=clock, source_factory=source_factory, trace=trace, store_type=store_type,
            request_settings=request_settings, publish_history=publish_history, restore_trace=restore_trace,
            include_prior_receipts=include_prior_receipts,
        )
        self._make_assessor, self._save_result = make_assessor, save_result
        self._verification_calls = verification_calls if verification_calls is not None else self
        self._before_completion, self._finish_role = before_completion, finish_role

    async def run(self, execution_id: str) -> ToolEpisodeHistory:
        return await run_fixed_roles(self, execution_id)

    async def accept(self, execution_id: str) -> AcceptanceObserved:
        """Run the verifier once and use its result in the record and final decision."""
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.acceptance is not None:
                raise PersistenceError("OUTPUT_REVIEW_ALREADY_STARTED", "inspect original acceptance; never assess twice")
            if (not isinstance(history.execution, (FiveRoleExecution, NeutralRoleExecution))
                or not isinstance(history.reservation, FiveRoleCallReserved)
                or history.result is None or history.consumption is None
                or len(history.admissions) != 4):
                raise PersistenceError("USED_PLANNING_REPLY_REQUIRED", "Use the planning reply already recorded for this run.")
            response = history.response()
            if not isinstance(response, CommonRoleResponse) or response.payload is None:
                raise PersistenceError(SAVED_PLANNING_INPUT_REQUIRED, "original planning payload required")
            candidate = bind_semantic_payload(response.payload, history.reservation.payload_scope)
            ctx = history.reservation.payload_scope.context
            ctx = CommonOutputContext.model_validate(ctx.model_copy(update={
                "counts": ctx.counts.model_copy(update={"agent_call_count": history.provider_calls})}))
            entry = CommonAcceptanceStarted(kind="common_acceptance_started",
                planning_call_id=history.result.result.call_id, candidate=candidate, context=ctx,
                source_receipt_ids=history.reservation.source_receipt_ids,
                source_material="", prefix_hash=history.last_hash,
                prefix_provider_calls=history.provider_calls)
            request = common_source_request(replace(history, acceptance=entry))
            await self._store.active(connection, history.basis)
            loaded = await load_decision_sources(self._store.sources, connection, request)
            material = loaded.material(request)
            entry = entry.model_copy(update={"source_material": material.decode()})
            await self._store.append(connection, history, entry)
            again = await load_decision_sources(self._store.sources, connection, request)
            if again.material(request) != material:
                raise PersistenceError("OUTPUT_REVIEW_SOURCES_CHANGED", "acceptance entry sources changed")
            self._check()
        observer = _Observed()
        binding = CommonAcceptanceBinding(ctx.bundle, ctx.bundle.assessor,
            self._make_assessor(self._verification_calls, execution_id, entry), CommonSources(
                state_sources=loaded.reader, state_evaluation_reader=loaded.evaluations,
                state_context=loaded.contexts))
        try:
            result = await assess_common_output(candidate, ctx, binding=binding,
                recorder=observer, saved_state=loaded.state)
        except asyncio.CancelledError as cancelled:
            if observer.result is not None:
                try:
                    await self._complete(execution_id, entry, observer.result)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("ROLE_COMPLETION_SAVE_UNCERTAIN")
            raise
        return await self._complete(execution_id, entry, result)

    async def _complete(
        self, execution_id: str, entry: CommonAcceptanceStarted, result: CommonAcceptanceResult,
    ) -> AcceptanceObserved:
        if self._before_completion is not None:
            self._before_completion(execution_id)
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.acceptance is None or write_model_json(history.acceptance) != write_model_json(entry):
                raise PersistenceError("SAVED_OUTPUT_REVIEW_CHANGED", "original entry changed")
            request = common_source_request(history)
            state = await self._store.active(connection, history.basis)
            loaded = await load_decision_sources(self._store.sources, connection, request)
            if loaded.material(request) != entry.source_material.encode():
                raise PersistenceError("OUTPUT_REVIEW_SOURCES_CHANGED", "current acceptance sources changed")
            prepared = prepare_decision_from_review_result(entry.candidate, state, entry.context, result,
                assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
            completed = AcceptanceObserved(kind="acceptance_observed",
                acceptance=CommandAcceptance.model_validate({
                    "outcome": result.outcome, "observation": {"kind": OutputKind.WITH_CONTEXT,
                        "candidate": entry.candidate, "context": entry.context,
                        "output": result.output, "claim_checks": () if result.verification is None else result.verification.claim_checks},
                    "violations": [v.to_dict() for v in result.violations],
                    "operator_decision_requested": result.operator_decision_requested}),
                assessment=prepared.assessment, decision=prepared.decision,
                final_provider_calls=history.provider_calls)
            if self._save_result is not None:
                completed = self._save_result(completed, entry, result)
            await self._store.append(connection, history, completed)
            again = await load_decision_sources(self._store.sources, connection, request)
            if again.material(request) != entry.source_material.encode():
                raise PersistenceError("OUTPUT_REVIEW_SOURCES_CHANGED", "sources changed before completion publication")
            self._check()
        if self._finish_role is not None:
            self._finish_role()
        return completed


class _Observed:
    def __init__(self) -> None:
        self.result: CommonAcceptanceResult | None = None

    def record(self, result: CommonAcceptanceResult) -> None:
        if self.result is not None:
            raise ValueError("one verifier result is required")
        self.result = deepcopy(result)


class _Verifier:
    def __init__(
        self, calls: VerificationCalls, execution_id: str, entry: CommonAcceptanceStarted, *,
        select_sources: bool = False,
    ) -> None:
        self.calls, self.execution_id, self.entry = calls, execution_id, entry
        self.select_sources = select_sources

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        material = json.loads(self.entry.source_material)
        if _claim_material(claims).decode() != material["claims"]:
            raise PersistenceError(VERIFIER_CLAIMS_MISMATCH, "verifier must receive exact entry claim material")
        await self.calls.admit_next(self.execution_id)
        result = await self.calls.invoke(self.execution_id)
        if result.status != CALL_COMPLETED or result.tool_requests or result.completion_text is None:
            raise PersistenceError("SAVED_VERIFIER_REPLY_INVALID", "original verifier did not complete")
        response = (
            load_verification_source_reply(result.completion_text, self.entry.source_material)
            if self.select_sources else load_source_role_response(result.completion_text)
        )
        if (self.entry.context.basis.kind != "state"
            or response.role_id != ROLE_VERIFICATION or response.basis != self.entry.context.basis.state
            or response.role_profile != build_source_roles()[-1].version):
            raise PersistenceError("SAVED_VERIFIER_REPLY_INVALID", "response differs from original verifier role/basis")
        self.calls._check()
        return response.claim_checks



def build_five_role_runner(
    sources: SourceObservationStore, *, service_id: str, profile: FiveRoleProfile,
    adapter: InferenceAdapter, new_call_id: Callable[[], str], clock: Callable[[], str],
    source_factory: RoleSourceSelectionFactory, trace: TraceSession,
    prepare_request: Callable[[ToolEpisodeHistory, InferenceRequest], InferenceRequest] | None = None,
    can_cite_evidence: Callable[[AnyEvidenceRecord], bool] | None = None,
    include_prior_receipts: Callable[
        [AsyncConnection, ToolEpisodeHistory, tuple[str, ...]], Awaitable[tuple[str, ...]]
    ] | None = None,
    select_verifier_sources: bool = False,
) -> FixedRoleRun:
    return FixedRoleRun(
        sources, service_id=service_id, profile=profile, adapter=adapter, new_call_id=new_call_id,
        clock=clock, source_factory=source_factory, trace=trace, store_type=FiveRoleStore,
        request_settings=fixed_role_request_settings(
            build_source_roles(), prepare_request=prepare_request, can_cite_evidence=can_cite_evidence,
            select_verifier_sources=select_verifier_sources,
        ),
        make_assessor=partial(_Verifier, select_sources=select_verifier_sources),
        include_prior_receipts=include_prior_receipts,
    )
