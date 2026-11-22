"""Owned fixed five-role output3 composition over the common episode/tool driver."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from typing import ClassVar

from incident_platform.agents.common_response import CommonRoleResponse, load_common_role_response
from incident_platform.agents.common_roles import common_roles
from incident_platform.agents.fixed_schedule import drive_fixed_roles
from incident_platform.agents.roles import RoleDefinition, RoleId
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.experiments.payload_scope import freeze_payload_scope
from incident_platform.experiments.semantic_payload import PayloadScope, bind_semantic_payload
from incident_platform.inference.model import InferenceRequest, Message
from incident_platform.output.common_acceptance import (
    CommonAcceptanceBinding,
    CommonAcceptanceResult,
    CommonAssessor,
    _claim_material,
    assess_common_output,
)
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonSources, CommonVerificationClaim
from incident_platform.output.terminal import _prepare_observed_output3
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
    FiveRoleExecution,
    FiveRoleProfile,
)
from incident_platform.persistence.neutral_role_records import (
    NeutralRoleExecution,
    NeutralRoleProfile,
)
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import AcceptanceObserved, exact_bytes
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_producer import OwnedRoleToolProducer
from incident_platform.persistence.role_tool_store import FiveRoleStore, RoleToolStore
from incident_platform.persistence.terminal_records import CommandAcceptance, TerminalCommandRequest
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import bind_incident_state
from incident_platform.tools.source_material import SourceMaterial


def common_source_request(history: ToolEpisodeHistory) -> TerminalCommandRequest:
    entry = history.acceptance
    if entry is None or not isinstance(history.execution, (FiveRoleExecution, NeutralRoleExecution)):
        raise PersistenceError("OWNED_COMMON_ACCEPTANCE", "original owned output3 entry required")
    execution = history.execution
    command_id = identity("five-role-terminal", json.dumps([execution.owner_id, execution.execution_id], separators=(",", ":")), 0)
    return TerminalCommandRequest.model_validate({
        "schema_id": "terminal_command_request", "schema_version": "1.0.0",
        "command_id": command_id, "delta_id": command_id,
        "event_id": command_id, "service_id": execution.owner_id,
        "reason": "Original owned fixed five-role acceptance.",
        "intent": {"kind": "output3", "execution": {"owner_id": execution.owner_id,
            "execution_id": execution.execution_id, "config_hash": execution.profile_hash},
            "candidate": entry.candidate, "context": entry.context,
            "source_receipt_ids": entry.source_receipt_ids},
    })


class OwnedFiveRoleProducer(OwnedRoleToolProducer):
    store_type: ClassVar[type[RoleToolStore]] = FiveRoleStore
    response_model = CommonRoleResponse

    def _roles(self) -> tuple[RoleDefinition, ...]:
        return common_roles()

    def _source_delivery(self, role: str) -> bool:
        return role in {"sop_context_retrieval", "planning", "verification"}

    def _scope(self, history: ToolEpisodeHistory, session: RoleStateSession,
               material: SourceMaterial) -> PayloadScope:
        profile = self._store.profile
        if not isinstance(profile, (FiveRoleProfile, NeutralRoleProfile)):
            raise PersistenceError("OWNED_COMMON_PROFILE", "exact installed full role profile required")
        state = session.current_state
        ctx = CommonOutputContext.model_validate({
            "schema_id": "output_acceptance_context", "schema_version": "1.0.0",
            "run_id": state.run_id, "incident_id": state.incident_id,
            "basis": {"kind": "state", "state": bind_incident_state(state)},
            "evidence_sources": [{"run_id": ref.run_id, "evidence_id": ref.evidence_id,
                "schema_id": session.canonical_evidence[(ref.run_id, ref.evidence_id)].schema_id,
                "schema_version": session.canonical_evidence[(ref.run_id, ref.evidence_id)].schema_version}
                for ref in state.evidence_refs],
            "sop_evaluations": material.selection.evaluations,
            "dt_contexts": material.selection.contexts,
            "counts": {"agent_call_count": history.provider_calls,
                "retrieval_count": state.routing_metadata.retrieval_count,
                "replan_count": state.routing_metadata.replan_count},
            "bundle": profile.acceptance,
        })
        if history.acceptance is not None and exact_bytes(ctx) != exact_bytes(history.acceptance.context):
            raise PersistenceError("OWNED_COMMON_CONTEXT_DRIFT", "verifier must use exact original acceptance entry")
        return freeze_payload_scope(ctx, CommonSources(state_sources=session.source_reader,
            state_evaluation_owner=session.evaluation_owner, state_context=session.context_service), state)

    def _reserve_call(self, history: ToolEpisodeHistory, request: InferenceRequest,
                      ids: tuple[str, ...], material: SourceMaterial,
                      scope: PayloadScope | None) -> FiveRoleCallReserved:
        if scope is None:
            raise PersistenceError("OWNED_COMMON_SCOPE", "actual pre-call payload scope required")
        return FiveRoleCallReserved(kind="call_reserved", request=request,
            source_receipt_ids=ids, material=material,
            source_profile=self._store.profile.source_profile,
            source_read_count=None, source_read_availability="not_instrumented", payload_scope=scope)

    def _additional_messages(self, history: ToolEpisodeHistory) -> tuple[Message, ...]:
        if history.acceptance is None:
            return ()
        entry = history.acceptance
        return (Message(role="user", content=json.dumps({
            "acceptance_candidate": entry.candidate.model_dump(mode="json"),
            "acceptance_context": entry.context.model_dump(mode="json"),
            "verification_material": json.loads(entry.source_material),
        }, sort_keys=True)),)

    async def inspect_structure(self, execution_id: str) -> ToolEpisodeHistory:
        """Actual stored chain only: no semantic assessment or current permission claim."""
        self._check()
        async with read_transaction(self._store.sources.engine) as connection:
            result = await connection.run_sync(self._store.load_on, execution_id)
        self._check()
        return result

    async def run(self, execution_id: str) -> ToolEpisodeHistory:
        """One fresh fixed attempt; existing reservations are inspectable, never redispatched."""
        original = await self.inspect(execution_id)
        if original.events:
            raise PersistenceError("OWNED_COMMON_ALREADY_STARTED", "inspect or reconcile the owned attempt; never rerun")

        async def stage(role: RoleId) -> None:
            if role == "verification":
                await self.accept(execution_id)
                return
            await self.admit_next(execution_id)
            while True:
                result = await self.invoke(execution_id)
                if result.status != "completed":
                    raise PersistenceError("OWNED_COMMON_CALL_FAILED", "actual role call did not complete")
                if result.tool_requests:
                    await self.execute_tool(execution_id, result.call_id)
                    await self.commit_tool(execution_id, result.call_id)
                    await self.refresh(execution_id, result.call_id)
                else:
                    await self.consume(execution_id, result.call_id,
                        identity("role-response", json.dumps([execution_id, result.call_id], separators=(",", ":")), 0))
                    break

        await drive_fixed_roles(stage)
        return await self.inspect(execution_id)


    def _assessor(self, execution_id: str, entry: CommonAcceptanceStarted) -> CommonAssessor:
        return _Verifier(self, execution_id, entry)

    async def accept(self, execution_id: str) -> AcceptanceObserved:
        """The live verifier runs once; both retention and terminal preparation consume it."""
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.acceptance is not None:
                raise PersistenceError("OWNED_COMMON_ACCEPTANCE_STARTED", "inspect original acceptance; never assess twice")
            if (not isinstance(history.execution, (FiveRoleExecution, NeutralRoleExecution))
                or not isinstance(history.reservation, FiveRoleCallReserved)
                or history.result is None or history.consumption is None
                or len(history.admissions) != 4):
                raise PersistenceError("OWNED_COMMON_PLANNING", "owned consumed planning response required")
            response = history.response()
            if not isinstance(response, CommonRoleResponse) or response.payload is None:
                raise PersistenceError("OWNED_COMMON_PAYLOAD", "original planning payload required")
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
            loaded = await load_terminal_sources(self._store.sources, connection, request)
            material = loaded.material(request)
            entry = entry.model_copy(update={"source_material": material.decode()})
            await self._store.append(connection, history, entry)
            again = await load_terminal_sources(self._store.sources, connection, request)
            if again.material(request) != material:
                raise PersistenceError("OWNED_COMMON_SOURCE_DRIFT", "acceptance entry sources changed")
            self._check()
        observer = _Observed()
        binding = CommonAcceptanceBinding(ctx.bundle, ctx.bundle.assessor,
            self._assessor(execution_id, entry), CommonSources(
                state_sources=loaded.reader, state_evaluation_owner=loaded.evaluations,
                state_context=loaded.contexts))
        try:
            result = await assess_common_output(candidate, ctx, binding=binding,
                recorder=observer, retained_state=loaded.state)
        except asyncio.CancelledError as cancelled:
            if observer.result is not None:
                try:
                    await self._complete(execution_id, entry, observer.result)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("OWNED_COMMON_COMPLETION_UNCERTAIN")
            raise
        return await self._complete(execution_id, entry, result)

    def _completion_observation(self, completed: AcceptanceObserved,
                                entry: CommonAcceptanceStarted,
                                result: CommonAcceptanceResult) -> AcceptanceObserved:
        """Exact legacy observation; new capabilities may retain additional live detail."""
        return completed

    async def _complete(self, execution_id: str, entry: CommonAcceptanceStarted,
                        result: CommonAcceptanceResult) -> AcceptanceObserved:
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.acceptance is None or exact_bytes(history.acceptance) != exact_bytes(entry):
                raise PersistenceError("OWNED_COMMON_ACCEPTANCE_DRIFT", "original entry changed")
            request = common_source_request(history)
            state = await self._store.active(connection, history.basis)
            loaded = await load_terminal_sources(self._store.sources, connection, request)
            if loaded.material(request) != entry.source_material.encode():
                raise PersistenceError("OWNED_COMMON_SOURCE_DRIFT", "current acceptance sources changed")
            prepared = _prepare_observed_output3(entry.candidate, state, entry.context, result,
                assessment_id=request.command_id, decision_id=request.command_id, reason=request.reason)
            completed = AcceptanceObserved(kind="acceptance_observed",
                acceptance=CommandAcceptance.model_validate({
                    "outcome": result.outcome, "observation": {"kind": "output3",
                        "candidate": entry.candidate, "context": entry.context,
                        "output": result.output, "judgments": () if result.verification is None else result.verification.judgments},
                    "violations": [v.to_dict() for v in result.violations],
                    "operator_decision_requested": result.operator_decision_requested}),
                assessment=prepared.assessment, decision=prepared.decision,
                final_provider_calls=history.provider_calls)
            completed = self._completion_observation(completed, entry, result)
            await self._store.append(connection, history, completed)
            again = await load_terminal_sources(self._store.sources, connection, request)
            if again.material(request) != entry.source_material.encode():
                raise PersistenceError("OWNED_COMMON_SOURCE_DRIFT", "sources changed before completion publication")
            self._check()
        return completed


class _Observed:
    def __init__(self) -> None:
        self.result: CommonAcceptanceResult | None = None

    def record(self, result: CommonAcceptanceResult) -> None:
        if self.result is not None:
            raise ValueError("one live acceptance observation required")
        self.result = deepcopy(result)


class _Verifier:
    def __init__(self, producer: OwnedFiveRoleProducer, execution_id: str,
                 entry: CommonAcceptanceStarted) -> None:
        self.producer, self.execution_id, self.entry = producer, execution_id, entry

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        material = json.loads(self.entry.source_material)
        if _claim_material(claims).decode() != material["claims"]:
            raise PersistenceError("OWNED_COMMON_CLAIMS", "verifier must receive exact entry claim material")
        await self.producer.admit_next(self.execution_id)
        result = await self.producer.invoke(self.execution_id)
        if result.status != "completed" or result.tool_requests or result.completion_text is None:
            raise PersistenceError("OWNED_COMMON_VERIFIER", "original verifier did not complete")
        response = load_common_role_response(result.completion_text)
        if (self.entry.context.basis.kind != "state"
            or response.role_id != "verification" or response.basis != self.entry.context.basis.state
            or response.role_version != common_roles()[-1].version):
            raise PersistenceError("OWNED_COMMON_VERIFIER", "response differs from original verifier role/basis")
        self.producer._check()
        return response.judgments
