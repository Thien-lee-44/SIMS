"""Run reserved model calls and check replies against PostgreSQL receipts."""

import asyncio
import json
from collections.abc import Callable
from copy import deepcopy

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_VERIFICATION, RoleId
from incident_platform.agents.role_input import build_role_input
from incident_platform.agents.roles import role_definition
from incident_platform.agents.state_session import role_actor
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.inference.model import (
    CALL_COMPLETED,
    ROLE_INPUT_FIELD,
    InferenceRequest,
    InferenceResult,
    Message,
    RunContext,
)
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
from incident_platform.output.final_decision import DecisionAssessment, _material, _prepare
from incident_platform.output.full_validator import FullOutputContext, VerificationClaim
from incident_platform.output.model import OutputKind
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.persistence.associations import state_source_reader
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_REQUEST,
    CommandAcceptance,
    DecisionCommandRequest,
    StateReviewIntent,
)
from incident_platform.persistence.decisions.final_decision_sources import (
    LoadedDecisionSources,
    load_decision_sources,
)
from incident_platform.persistence.errors import (
    ROLE_RUN_UNSUPPORTED,
    ROLE_SETTINGS_CHANGED,
    ROLE_SOURCES_CHANGED,
    PersistenceError,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.role_execution_history import RoleExecutionHistory
from incident_platform.persistence.roles.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    RunRoleSettings,
)
from incident_platform.persistence.roles.role_history_store import RoleHistoryStore
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.final_state import DECISION_ASSESSMENT


class _Observed:
    def __init__(self, recorder: AcceptanceRecorder) -> None:
        self.recorder = recorder
        self.result: AcceptanceResult | None = None

    def record(self, result: AcceptanceResult) -> None:
        if self.result is not None:
            raise ValueError("the output check can publish its result once")
        self.result = deepcopy(result)
        # Copy the result so the recorder cannot change the final decision inputs.
        self.recorder.record(deepcopy(result))


class RoleCallRunner:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        profile: RunRoleSettings,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
    ) -> None:
        self._sources = sources
        self._history_store = RoleHistoryStore(sources.engine, service_id, profile)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._profile_bytes = write_model_json(self._history_store.profile)
        self._check_installation()

    def _check_installation(self) -> None:
        if (
            write_model_json(self._history_store.profile) != self._profile_bytes
            or self._adapter.provider != self._history_store.profile.model.provider
        ):
            raise PersistenceError(
                ROLE_SETTINGS_CHANGED, "the configured roles or model adapter changed"
            )

    async def start(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> RoleExecutionHistory:
        self._check_installation()
        return await self._history_store.create(execution_id, run_id, incident_id, trace_id)

    async def inspect(self, execution_id: str) -> RoleExecutionHistory:
        return await self._history_store.inspect(execution_id)

    async def invoke(self, execution_id: str, role_id: RoleId) -> InferenceResult:
        if role_id in {ROLE_VERIFICATION, ROLE_SOP_CONTEXT_RETRIEVAL}:
            raise PersistenceError(
                ROLE_RUN_UNSUPPORTED,
                "The output checker runs verification. Save a source read's start before running it.",
            )
        return await self._call(execution_id, role_id, extra={}, verification=False)

    async def _call(
        self, execution_id: str, role_id: RoleId, *, extra: dict[str, object], verification: bool
    ) -> InferenceResult:
        self._check_installation()
        history = await self._history_store.inspect(execution_id)
        role = role_definition(role_id)
        async with write_transaction(self._sources.engine) as connection:
            state = await self._history_store._active(connection, history.execution.basis)
            reader = await state_source_reader(connection, state, (), self._sources._resolver)
            records = {}
            for reference in state.evidence_refs:
                raw = reader._evidence.get((state.run_id, reference.evidence_id))
                if raw is None:
                    raise PersistenceError(
                        "ROLE_EVIDENCE_MISSING", "the stored evidence is unavailable"
                    )
                records[(state.run_id, reference.evidence_id)] = load_evidence_json(raw)
            role_input = build_role_input(role, state, records)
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
                    content=operator_response_instructions(role.instructions, role_id, role_input.json_text)
                    + "\nResponse JSON Schema: "
                    + json.dumps(RoleResponse.model_json_schema(), sort_keys=True),
                ),
                Message(
                    role="user",
                    content=json.dumps(
                        {
                            ROLE_INPUT_FIELD: json.loads(role_input.json_text),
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
        reserved = await self._history_store._append(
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
                    await self._history_store._append(
                        reserved,
                        CallObserved(kind="call_observed", result=recorder.results[0]),
                        require_active=False,
                    )
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("ROLE_RESULT_SAVE_UNCONFIRMED")
            raise
        # Store the original result even if a later installation/head check fails.
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError(
                "ROLE_RESULT_UNAVAILABLE", "the model call result is incomplete"
            )
        await self._history_store._append(
            reserved, CallObserved(kind="call_observed", result=result), require_active=False
        )
        self._check_installation()
        return result

    def _source_request(
        self,
        history: RoleExecutionHistory,
        context: FullOutputContext,
        receipt_ids: tuple[str, ...],
    ) -> DecisionCommandRequest:
        """Build the input for the source check."""
        return DecisionCommandRequest.model_validate(
            {
                "schema_id": DECISION_REQUEST,
                "command_id": history.execution.execution_id,
                "delta_id": history.execution.execution_id,
                "event_id": history.execution.execution_id,
                "service_id": history.execution.service_id,
                "reason": "Read sources for the role output check.",
                "intent": {
                    "kind": OutputKind.STATE,
                    "execution": {
                        "service_id": history.execution.service_id,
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
        history = await self._history_store.inspect(execution_id)
        if history.completed is not None:
            # Read the saved output check to avoid calling the verifier again.
            raise PersistenceError(
                "ROLE_OUTPUT_ALREADY_CHECKED", "use the saved output check"
            )
        if history.acceptance is not None or history.call_without_result is not None:
            raise PersistenceError(
                "WAIT_FOR_VERIFIER_CALL", "wait for the previous verifier call to finish"
            )
        ctx = FullOutputContext.model_validate(copy_source_values(context))
        source_limits = history.execution.profile.resources.source_material_policy
        if (
            len(ctx.sop_evaluations) > source_limits.max_evaluations
            or len(ctx.dt_contexts) > source_limits.max_contexts
        ):
            raise PersistenceError(
                "ROLE_SOURCE_LIMIT_EXCEEDED", "the output check asked for too many sources"
            )
        request = self._source_request(history, ctx, tuple(source_receipt_ids))
        async with write_transaction(self._sources.engine) as connection:
            state = await self._history_store._active(connection, history.execution.basis)
            loaded = await load_decision_sources(self._sources, connection, request)
            material = loaded.material(request)
        if len(material.decode()) > history.execution.profile.limits.max_input_chars:
            raise PersistenceError(
                "ROLE_INPUT_LIMIT_EXCEEDED", "claim inputs exceed the verifier limit"
            )
        intent = request.intent
        assert isinstance(intent, StateReviewIntent) and intent.kind == OutputKind.STATE
        entry = AcceptanceStarted(
            kind="acceptance_started",
            candidate=intent.candidate,
            context=ctx,
            source_receipt_ids=intent.source_receipt_ids,
            source_material=material.decode(),
            prefix_hash=history.last_hash,
            prefix_provider_calls=history.provider_calls,
        )
        await self._history_store._append(history, entry, require_active=True)
        observer = _Observed(recorder)
        assessor = _SaveVerifierReply(self, execution_id, loaded, request, material)
        result = await assess_full_output(
            entry.candidate,
            ctx,
            saved_state=state,
            source_reader=loaded.reader,
            evaluation_reader=loaded.evaluations,
            context_service=loaded.contexts,
            assessor=assessor,
            recorder=observer,
        )
        self._check_installation()
        final = await self._history_store.inspect(execution_id)
        observation = {
            "kind": OutputKind.STATE,
            "policy": history.execution.profile.acceptance,
            "context": ctx,
            "candidate": entry.candidate,
            "output": result.output,
            "claim_checks": () if result.verification is None else result.verification.claim_checks,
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
        if result.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}:
            assessment = DecisionAssessment.model_validate(
                {
                    "schema_id": DECISION_ASSESSMENT,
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
            actual = await load_decision_sources(self._sources, connection, request)
            if actual.material(request) != material:
                raise PersistenceError(
                    ROLE_SOURCES_CHANGED, "the sources changed before the check"
                )
            # Loading data calls the installed stores. Recheck after
            # both checks while the transaction can still roll back.
            self._check_installation()

        await self._history_store._append(final, completed, require_active=True, source_guard=guard)
        self._check_installation()
        return completed


class _SaveVerifierReply:
    def __init__(
        self,
        producer: RoleCallRunner,
        execution_id: str,
        loaded: LoadedDecisionSources,
        request: DecisionCommandRequest,
        material: bytes,
    ) -> None:
        self.producer, self.execution_id, self.loaded = producer, execution_id, loaded
        self.request, self.material = request, material

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        original = _material(claims)
        task = asyncio.create_task(
            self.producer._call(
                self.execution_id,
                ROLE_VERIFICATION,
                extra={"material_claims": json.loads(original)},
                verification=True,
            )
        )
        timeout = self.producer._history_store.profile.acceptance.assessor_timeout_ms
        try:
            async with asyncio.timeout(timeout / 1000):
                result = await asyncio.shield(task)
        finally:
            _abandon(task)
        if self.loaded.material(self.request) != self.material or _material(claims) != original:
            raise ValueError("the sources provided to the verifier changed")
        if result.status != CALL_COMPLETED or result.tool_requests or result.completion_text is None:
            raise ValueError("the verifier reply is incomplete")
        response = load_role_response(result.completion_text)
        if response.role_id != ROLE_VERIFICATION or response.basis != self.request.before:
            raise ValueError("the verifier reply does not match its original inputs")
        return [check.model_dump(mode="json") for check in response.claim_checks]
