"""Executable live producer over owned PostgreSQL receipts, without terminal commit.

The foundation intentionally refuses retrieval/replan episodes and State proposals.
It runs actual installed InferencePort calls; there is no import/register-result API.
"""

import asyncio
import json
from collections.abc import Callable
from copy import deepcopy

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.projections import project_role_state
from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.roles import RoleId, role_definition
from incident_platform.agents.state_session import role_actor
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.inference.model import InferenceRequest, InferenceResult, Message, RunContext
from incident_platform.inference.port import (
    InferenceAdapter,
    InferencePort,
    InMemoryCallRecorder,
    _abandon,
)
from incident_platform.output.acceptance import (
    AcceptanceRecorder,
    AcceptanceResult,
    assess_full_output,
)
from incident_platform.output.full_validator import FullOutputContext, VerificationClaim
from incident_platform.output.terminal import TerminalAssessment, _material, _prepare
from incident_platform.persistence.associations import state_source_reader
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.role_execution_history import RoleExecutionHistory
from incident_platform.persistence.role_execution_journal import RoleExecutionJournal
from incident_platform.persistence.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    OwnedRoleProfile,
    exact_bytes,
)
from incident_platform.persistence.terminal_records import CommandAcceptance, TerminalCommandRequest
from incident_platform.persistence.terminal_sources import (
    LoadedTerminalSources,
    load_terminal_sources,
)
from incident_platform.persistence.transaction import write_transaction


class _Observed:
    def __init__(self, recorder: AcceptanceRecorder) -> None:
        self.recorder = recorder
        self.result: AcceptanceResult | None = None

    def record(self, result: AcceptanceResult) -> None:
        if self.result is not None:
            raise ValueError("live acceptance cannot publish twice")
        self.result = deepcopy(result)
        # Recorder callbacks receive an independent observation, never the live
        # object subsequently converted into owned terminal preparation.
        self.recorder.record(deepcopy(result))


class OwnedRoleProducer:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        owner_id: str,
        profile: OwnedRoleProfile,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
    ) -> None:
        self._sources = sources
        self._journal = RoleExecutionJournal(sources.engine, owner_id, profile)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._profile_bytes = exact_bytes(self._journal.profile)
        self._check_installation()

    def _check_installation(self) -> None:
        if (
            exact_bytes(self._journal.profile) != self._profile_bytes
            or self._adapter.provider != self._journal.profile.model.provider
        ):
            raise PersistenceError(
                "OWNED_ROLE_INSTALLATION_DRIFT", "installed profile/provider changed"
            )

    async def start(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> RoleExecutionHistory:
        self._check_installation()
        return await self._journal.create(execution_id, run_id, incident_id, trace_id)

    async def inspect(self, execution_id: str) -> RoleExecutionHistory:
        return await self._journal.inspect(execution_id)

    async def invoke(self, execution_id: str, role_id: RoleId) -> InferenceResult:
        if role_id in {"verification", "sop_context_retrieval"}:
            raise PersistenceError(
                "OWNED_ROLE_CAPABILITY",
                "verification is owned by acceptance; retrieval requires durable admission",
            )
        return await self._call(execution_id, role_id, extra={}, verification=False)

    async def _call(
        self, execution_id: str, role_id: RoleId, *, extra: dict[str, object], verification: bool
    ) -> InferenceResult:
        self._check_installation()
        history = await self._journal.inspect(execution_id)
        role = role_definition(role_id)
        async with write_transaction(self._sources.engine) as connection:
            state = await self._journal._active(connection, history.execution.basis)
            reader = await state_source_reader(connection, state, (), self._sources._resolver)
            records = {}
            for reference in state.evidence_refs:
                raw = reader._evidence.get((state.run_id, reference.evidence_id))
                if raw is None:
                    raise PersistenceError(
                        "OWNED_ROLE_EVIDENCE_MISSING", "canonical evidence is unavailable"
                    )
                records[(state.run_id, reference.evidence_id)] = load_evidence_json(raw)
            projection = project_role_state(role, state, records)
        profile = history.execution.profile
        request = InferenceRequest(
            call_id=self._new_call_id(),
            context=RunContext(
                run_id=state.run_id,
                incident_id=state.incident_id,
                trace_id=history.execution.trace_id,
                state_version=state.state_version,
                role=role_id,
            ),
            model=profile.model,
            settings=profile.settings,
            prompt=role.prompt,
            messages=(
                Message(
                    role="system",
                    content=role.instructions
                    + "\nResponse JSON Schema: "
                    + json.dumps(RoleResponse.model_json_schema(), sort_keys=True),
                ),
                Message(
                    role="user",
                    content=json.dumps(
                        {
                            "projection": json.loads(projection.json_text),
                            "installed_actor": role_actor(role).model_dump(mode="json"),
                            "permitted_delta_operations": role.allowed_operations,
                            "source_material": {},
                            **extra,
                        },
                        sort_keys=True,
                    ),
                ),
            ),
            allowed_tools=role.allowed_tools,
            timeout_ms=profile.timeout_ms,
        )
        reserved = await self._journal._append(
            history,
            CallReserved(
                kind="call_reserved",
                request=request,
                phase="verification" if verification else "reasoning",
            ),
            require_active=True,
        )
        recorder = InMemoryCallRecorder()
        port = InferencePort(self._adapter, limits=profile.limits, recorder=recorder)
        self._check_installation()
        try:
            result = await port.invoke(request)
        except asyncio.CancelledError as cancelled:
            if len(recorder.results) == 1:
                try:
                    await self._journal._append(
                        reserved,
                        CallObserved(kind="call_observed", result=recorder.results[0]),
                        require_active=False,
                    )
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("OWNED_ROLE_RESULT_RETENTION_UNCERTAIN")
            raise
        # Store the original result even if a later installation/head check fails.
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError(
                "OWNED_ROLE_RESULT_UNAVAILABLE", "actual port observation is incomplete"
            )
        await self._journal._append(
            reserved, CallObserved(kind="call_observed", result=result), require_active=False
        )
        self._check_installation()
        return result

    def _source_request(
        self,
        history: RoleExecutionHistory,
        context: FullOutputContext,
        receipt_ids: tuple[str, ...],
    ) -> TerminalCommandRequest:
        """Reuse only exact owned-source loading; this is not submitted to request1's command adapter."""
        return TerminalCommandRequest.model_validate(
            {
                "schema_id": "terminal_command_request",
                "schema_version": "1.0.0",
                "command_id": history.execution.execution_id,
                "delta_id": history.execution.execution_id,
                "event_id": history.execution.execution_id,
                "service_id": history.execution.owner_id,
                "reason": "Live role acceptance observation; no terminal State commit.",
                "intent": {
                    "kind": "output2",
                    "execution": {
                        "owner_id": history.execution.owner_id,
                        "execution_id": history.execution.execution_id,
                        "config_hash": history.execution.profile_hash,
                    },
                    "candidate": history.candidate().output,
                    "context": context,
                    "policy": history.execution.profile.acceptance,
                    "source_receipt_ids": receipt_ids,
                },
            }
        )

    async def accept(
        self,
        execution_id: str,
        context: FullOutputContext,
        *,
        source_receipt_ids: tuple[str, ...],
        recorder: AcceptanceRecorder,
    ) -> AcceptanceObserved:
        self._check_installation()
        history = await self._journal.inspect(execution_id)
        if history.completed is not None:
            # Historical read is explicit; accepting again would duplicate a live verifier.
            raise PersistenceError(
                "OWNED_ROLE_ALREADY_COMPLETE", "inspect the original acceptance; never reassess it"
            )
        if history.acceptance is not None or history.pending is not None:
            raise PersistenceError(
                "OWNED_ROLE_PENDING", "unresolved reservation cannot redispatch verification"
            )
        ctx = FullOutputContext.model_validate(source_snapshot(context))
        bounds = history.execution.profile.resources.source_material_policy
        if (
            len(ctx.sop_evaluations) > bounds.max_evaluations
            or len(ctx.dt_contexts) > bounds.max_contexts
        ):
            raise PersistenceError(
                "OWNED_ROLE_SOURCE_BOUND", "acceptance source selection exceeds frozen resources"
            )
        request = self._source_request(history, ctx, tuple(source_receipt_ids))
        async with write_transaction(self._sources.engine) as connection:
            state = await self._journal._active(connection, history.execution.basis)
            loaded = await load_terminal_sources(self._sources, connection, request)
            material = loaded.material(request)
        if len(material.decode()) > history.execution.profile.limits.max_input_chars:
            raise PersistenceError(
                "OWNED_ROLE_INPUT_BOUND", "claim material exceeds installed verifier input bound"
            )
        assert request.intent.kind == "output2"
        entry = AcceptanceStarted(
            kind="acceptance_started",
            candidate=request.intent.candidate,
            context=ctx,
            source_receipt_ids=request.intent.source_receipt_ids,
            source_material=material.decode(),
            prefix_hash=history.last_hash,
            prefix_provider_calls=history.provider_calls,
        )
        await self._journal._append(history, entry, require_active=True)
        observer = _Observed(recorder)
        assessor = _LiveVerifier(self, execution_id, loaded, request, material)
        result = await assess_full_output(
            entry.candidate,
            ctx,
            retained_state=state,
            source_reader=loaded.reader,
            evaluation_owner=loaded.evaluations,
            context_service=loaded.contexts,
            assessor=assessor,
            recorder=observer,
        )
        self._check_installation()
        final = await self._journal.inspect(execution_id)
        observation = {
            "kind": "output2",
            "policy": history.execution.profile.acceptance,
            "context": ctx,
            "candidate": entry.candidate,
            "output": result.output,
            "judgments": () if result.verification is None else result.verification.judgments,
        }
        acceptance = CommandAcceptance.model_validate(
            {
                "outcome": result.outcome,
                "observation": observation,
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
        assessment = None
        if result.outcome in {"accepted_recommendation", "human_handoff"}:
            assessment = TerminalAssessment.model_validate(
                {
                    "schema_id": "terminal_assessment",
                    "schema_version": "1.0.0",
                    "assessment_id": execution_id,
                    "outcome": result.outcome,
                    "observation": observation,
                    "violations": [v.to_dict() for v in result.violations],
                    "operator_decision_requested": result.operator_decision_requested,
                }
            )
        preparation = _prepare(state, result, assessment, execution_id, request.reason)
        completed = AcceptanceObserved(
            kind="acceptance_observed",
            acceptance=acceptance,
            assessment=preparation.assessment,
            decision=preparation.decision,
            final_provider_calls=final.provider_calls,
        )

        async def guard(connection: AsyncConnection) -> None:
            self._check_installation()
            actual = await load_terminal_sources(self._sources, connection, request)
            if actual.material(request) != material:
                raise PersistenceError(
                    "OWNED_ROLE_SOURCE_DRIFT", "original current source material changed"
                )
            # Loading and materialization invoke installed owners. Recheck after
            # both boundaries while publication can still roll back.
            self._check_installation()

        await self._journal._append(final, completed, require_active=True, source_guard=guard)
        self._check_installation()
        return completed


class _LiveVerifier:
    def __init__(
        self,
        producer: OwnedRoleProducer,
        execution_id: str,
        loaded: LoadedTerminalSources,
        request: TerminalCommandRequest,
        material: bytes,
    ) -> None:
        self.producer, self.execution_id, self.loaded = producer, execution_id, loaded
        self.request, self.material = request, material

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        original = _material(claims)
        task = asyncio.create_task(
            self.producer._call(
                self.execution_id,
                "verification",
                extra={"material_claims": json.loads(original)},
                verification=True,
            )
        )
        timeout = self.producer._journal.profile.acceptance.assessor_timeout_ms
        try:
            async with asyncio.timeout(timeout / 1000):
                result = await asyncio.shield(task)
        finally:
            _abandon(task)
        if self.loaded.material(self.request) != self.material or _material(claims) != original:
            raise ValueError("live verifier source material changed")
        if result.status != "completed" or result.tool_requests or result.completion_text is None:
            raise ValueError("live verifier did not produce a complete response")
        response = load_role_response(result.completion_text)
        if response.role_id != "verification" or response.basis != self.request.before:
            raise ValueError("live verifier response differs from its exact original basis")
        return [judgment.model_dump(mode="json") for judgment in response.judgments]
