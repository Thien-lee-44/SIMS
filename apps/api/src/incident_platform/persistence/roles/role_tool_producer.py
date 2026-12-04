"""Run source tools and model calls for a reserved role."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import RoleResponse
from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.role_input import build_role_input
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession, role_actor
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    DIGITAL_TWIN_SOURCE_TOOL,
    READ_DIGITAL_TWIN,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.inference.model import (
    ROLE_INPUT_FIELD,
    InferenceRequest,
    InferenceResult,
    Message,
    RunContext,
    ToolDeclaration,
)
from incident_platform.inference.port import InferenceAdapter, InMemoryCallRecorder
from incident_platform.output.operator_response import operator_response_instructions
from incident_platform.output.semantic_payload import PayloadScope
from incident_platform.persistence.adaptive.adaptive_role_records import SingleRoleProfile
from incident_platform.persistence.errors import (
    ROLE_CALL_NOT_READY,
    ROLE_HISTORY_INVALID,
    ROLE_RESULT_MISSING,
    ROLE_RESULT_SAVE_UNKNOWN,
    ROLE_SETTINGS_CHANGED,
    ROLE_SOURCE_ACCESS_DENIED,
    ROLE_SOURCES_CHANGED,
    SAVED_TOOL_CALL_MISMATCH,
    SOURCE_REFRESH_RECORD_MISMATCH,
    TOOL_SOURCE_RECORD_MISMATCH,
    TOOL_TRACE_MISMATCH,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import checked_id, source_document
from incident_platform.persistence.roles.five_role_records import (
    FiveRoleCallReserved,
    FiveRoleProfile,
)
from incident_platform.persistence.roles.role_execution_records import role_record_id
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_records import (
    DtRefreshRequest,
    SopRefreshRequest,
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolObserved,
    SourceToolRefreshed,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
    ToolEpisodeProfile,
    tool_roles,
)
from incident_platform.persistence.roles.role_tool_store import RoleToolStore
from incident_platform.persistence.roles.shared_verifier_run_records import NeutralRoleProfile
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.delta import INCREMENT_ROUTING_COUNTER
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import SUPPORTED_OPEN_INCIDENT_CHANGE_RULES
from incident_platform.tools.checked_state_sources import SourceMaterial
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import (
    TOOL_CALL_SUCCEEDED,
    CancelledToolExecution,
    ToolExecution,
    ToolScope,
)
from incident_platform.tools.source_contracts import (
    SourceToolDataKind,
    SourceToolObservation,
    SourceToolSelection,
    source_tool_definition,
    source_tool_resource_kind,
)
from incident_platform.tools.source_settings import state_source_profile
from incident_platform.tools.state_source_tools import (
    StateToolSources,
)
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    AgentActor,
    AvailableInput,
    InputRef,
    StateBasis,
)
from incident_platform.tracing.session import TraceSession

RoleSourceSelectionFactory = Callable[
    [AsyncConnection, IncidentState, tuple[DtContext, ...]], Awaitable[StateToolSources]
]


@dataclass(frozen=True)
class RoleRequestSettings:
    roles: tuple[RoleDefinition, ...]
    tool_roles: tuple[RoleDefinition, ...]
    state_roles: tuple[RoleDefinition, ...]
    response_model: type[BaseModel]
    source_roles: frozenset[str]
    build_scope: Callable[[ToolEpisodeHistory, RoleStateSession, SourceMaterial], PayloadScope] | None = None
    extra_messages: Callable[[ToolEpisodeHistory], tuple[Message, ...]] | None = None
    prepare_request: Callable[[ToolEpisodeHistory, InferenceRequest], InferenceRequest] | None = None
    verification_response_model: type[BaseModel] | None = None


class RoleEpisodeRunner:
    """Reserve, run and save calls and tools for the installed role settings."""

    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        profile: ToolEpisodeProfile | FiveRoleProfile | NeutralRoleProfile | SingleRoleProfile,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
        clock: Callable[[], str],
        source_factory: RoleSourceSelectionFactory,
        trace: TraceSession,
        store_type: type[RoleToolStore] = RoleToolStore,
        request_settings: RoleRequestSettings | None = None,
        include_prior_receipts: Callable[
            [AsyncConnection, ToolEpisodeHistory, tuple[str, ...]], Awaitable[tuple[str, ...]]
        ] | None = None,
        publish_history: Callable[[ToolEpisodeHistory], Awaitable[None]] | None = None,
        restore_trace: Callable[[ToolEpisodeHistory], None] | None = None,
    ) -> None:
        self._store = store_type(sources, service_id=service_id, profile=profile, clock=clock)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._source_factory, self._trace = source_factory, trace
        if request_settings is None:
            roles = tool_roles()
            request_settings = RoleRequestSettings(
                roles, roles, ROLE_SET[:-1], RoleResponse,
                frozenset({ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING}),
            )
        installed_order = tuple(role.role_id for role in self._store.profile.roles)
        tool_order = tuple(role_id for role_id in installed_order if role_id != ROLE_VERIFICATION)
        if (
            tuple(role.role_id for role in request_settings.roles) != installed_order
            or tuple(role.role_id for role in request_settings.state_roles) != installed_order
            or tuple(role.role_id for role in request_settings.tool_roles) != tool_order
        ):
            raise PersistenceError(
                ROLE_SETTINGS_CHANGED, "role order must match the installed settings"
            )
        self._request_settings = request_settings
        self._include_prior_receipts = include_prior_receipts
        self._publish_history = publish_history
        self._restore_role_trace = restore_trace
        self._check()

    def _check(self) -> None:
        self._store.check()
        if self._trace.read_trace().limits != self._store.profile.trace_limits:
            raise PersistenceError(ROLE_SETTINGS_CHANGED, "actual trace limits differ")
        if self._adapter.provider != self._store.profile.model.provider:
            raise PersistenceError(
                ROLE_SETTINGS_CHANGED, "The model provider does not match the role settings."
            )

    async def start(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> ToolEpisodeHistory:
        self._check()
        return await self._store.create(execution_id, run_id, incident_id, trace_id)

    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory:
        self._check()
        return await self._store.admit_next(execution_id)

    async def inspect(self, execution_id: str) -> ToolEpisodeHistory:
        self._check()
        return await self._store.inspect(execution_id)

    async def inspect_structure(self, execution_id: str) -> ToolEpisodeHistory:
        """Read the saved role history without granting current source access."""
        self._check()
        async with read_transaction(self._store.sources.engine) as connection:
            result = await connection.run_sync(self._store.load_on, execution_id)
        self._check()
        return result

    async def _save_role_history(self, history: ToolEpisodeHistory) -> None:
        if self._publish_history is not None:
            await self._publish_history(history)

    async def invoke(
        self, execution_id: str
    ) -> InferenceResult:
        """Source IDs are selectors; only actual current ledger production is delivered."""
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if (
                not history.admissions
                or (history.reservation is not None and history.tool_refreshed is None)
                or history.consumption is not None
            ):
                raise PersistenceError(
                    ROLE_CALL_NOT_READY,
                    "This role call cannot start. Check the saved role history.",
                )
            state = await self._store.active(connection, history.basis)
            settings = self._request_settings
            position = history.admissions[-1].ordinal
            role = settings.roles[position]
            context = RunContext(
                run_id=state.run_id,
                incident_id=state.incident_id,
                trace_id=history.execution.trace_id,
                state_version=state.state_version,
                role=role.role_id,
            )
            ids = await self._receipt_ids(connection, history)
            selected = await self._selectors(connection, history, state, ids)
            session, material, _ = await self._store.material(connection, state, ids, context)
            if role.role_id not in settings.source_roles and ids:
                raise PersistenceError(
                    ROLE_SOURCE_ACCESS_DENIED,
                    "This role cannot receive source records.",
                )
            role_input = build_role_input(settings.state_roles[position], state, session.stored_evidence)
            profile = self._store.profile
            payload_scope = settings.build_scope(history, session, material) if settings.build_scope else None
            if self._trace.context_ids != (state.run_id, history.execution.trace_id, state.incident_id):
                raise PersistenceError("ROLE_TRACE_SCOPE_MISMATCH", "actual trace differs from execution")
            response_model = (
                settings.verification_response_model
                if role.role_id == ROLE_VERIFICATION and settings.verification_response_model is not None
                else settings.response_model
            )
            request = InferenceRequest(
                call_id=checked_id(self._new_call_id()),
                context=context,
                model=profile.model,
                settings=profile.settings,
                prompt=role.prompt,
                messages=(
                    Message(
                        role="system",
                        content=operator_response_instructions(role.instructions, role.role_id, role_input.json_text) + "\nResponse JSON Schema: "
                        + json.dumps(response_model.model_json_schema(), sort_keys=True),
                    ),
                    Message(
                        role="user",
                        content=json.dumps(
                            {
                                ROLE_INPUT_FIELD: json.loads(role_input.json_text),
                                "installed_actor": role_actor(role).model_dump(mode="json"),
                                "supported_change_rules": sorted(SUPPORTED_OPEN_INCIDENT_CHANGE_RULES),
                                "permitted_delta_operations": tuple(
                                    op
                                    for op in role.allowed_operations
                                    if op != INCREMENT_ROUTING_COUNTER
                                ),
                                "source_material": material.model_dump(mode="json"),
                                "source_resources": {"sop": list(selected.evaluations), "dt": list(selected.queries)},
                                **({"payload_scope": payload_scope.model_dump(mode="json")}
                                   if payload_scope is not None else {}),
                            },
                            sort_keys=True,
                        ),
                    ),
                    *(settings.extra_messages(history) if settings.extra_messages else ()),
                ),
                allowed_tools=role.allowed_tools,
                timeout_ms=profile.timeout_ms,
            )
            if settings.prepare_request is not None:
                request = settings.prepare_request(history, request)
            call_fields = {
                "kind": "call_reserved", "request": request, "source_receipt_ids": ids,
                "material": material, "source_profile": profile.source_profile, "source_read_count": None,
                "source_read_availability": "not_instrumented",
            }
            reservation: ToolCallReserved | FiveRoleCallReserved
            if payload_scope is None:
                reservation = ToolCallReserved.model_validate(call_fields)
            else:
                reservation = FiveRoleCallReserved.model_validate(call_fields | {"payload_scope": payload_scope})
            reserved = await self._store.append(connection, history, reservation)
            _, final_material, _ = await self._store.material(connection, state, ids, context)
            if write_model_json(final_material) != write_model_json(material):
                raise PersistenceError(
                    ROLE_SOURCES_CHANGED, "The sources changed before the model call was saved."
                )
            await self._selectors(connection, history, state, ids)
            self._check()
        await self._save_role_history(reserved)
        self._check()
        self._restore_trace(history)
        offset = len(self._trace.read_trace().events)
        recorder = InMemoryCallRecorder()
        port = TracedInferencePort(self._adapter, limits=self._store.profile.limits, recorder=recorder,
            session=self._trace, clock=lambda: datetime.fromisoformat(self._store.clock()), monotonic=time.monotonic)
        self._check()
        try:
            result = await port.invoke(request, scope=InferenceTraceScope(
                actor=AgentActor.for_role(role.role_id, role.version),
                basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=reserved.basis),
                request_input=AvailableInput(status="available", reference=InputRef(
                    input_id=request.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None,
            ))
        except asyncio.CancelledError as cancelled:
            if len(recorder.results) == 1:
                try:
                    await self._observe(reserved, recorder.results[0], offset)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note(ROLE_RESULT_SAVE_UNKNOWN)
            raise
        except Exception as failed:
            # Keep a genuine completed provider observation even if trace finishing
            # failed. An unfinished call cannot approve a tool or state change.
            if len(recorder.results) == 1:
                try:
                    await self._observe(reserved, recorder.results[0], offset)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    failed.add_note(ROLE_RESULT_SAVE_UNKNOWN)
            raise
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError(ROLE_RESULT_MISSING, "The original model result is missing.")
        await self._observe(reserved, result, offset)
        self._check()
        return result

    async def _observe(self, reserved: ToolEpisodeHistory, result: InferenceResult, offset: int) -> None:
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError(
                    ROLE_HISTORY_INVALID, "The saved call changed before its result arrived."
                )
            observed = await self._store.append(
                connection, current, ToolCallObserved(kind="call_observed", result=result, events=self._trace.read_trace().events[offset:])
            )
        await self._save_role_history(observed)
        self._check()

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> ToolEpisodeHistory:
        self._check()
        return await self._store.consume(execution_id, call_id, command_id)

    async def _receipt_ids(self, connection: AsyncConnection, history: ToolEpisodeHistory) -> tuple[str, ...]:
        ids = []
        reserved = None
        for event in history.events:
            observation = event.observation
            if observation.kind == "source_tool_reserved":
                reserved = observation
            elif isinstance(observation, SourceToolObserved) and observation.status == TOOL_CALL_SUCCEEDED:
                assert reserved is not None
                ids.append(reserved.observation_receipt_id)
            elif isinstance(observation, SourceRefreshObserved):
                ids.append(observation.receipt_id)
            elif isinstance(observation, SourceToolRefreshed):
                ids.extend(observation.receipt_ids)
        result = []
        for receipt_id in dict.fromkeys(ids):
            receipt = await read_observation(connection, receipt_id)
            if receipt is None:
                raise PersistenceError(TOOL_SOURCE_RECORD_MISMATCH, "actual production disappeared")
            if receipt.basis == history.basis:
                result.append(receipt_id)
        read_ids = tuple(result)
        if self._include_prior_receipts is not None:
            return await self._include_prior_receipts(connection, history, read_ids)
        return read_ids

    async def _selectors(self, connection: AsyncConnection, history: ToolEpisodeHistory, state: IncidentState, ids: tuple[str, ...], *, lock: bool = True) -> StateToolSources:
        from incident_platform.state.loader import parse_incident_state
        contexts = []
        for receipt_id in ids:
            receipt = await read_observation(connection, receipt_id)
            if receipt is None or receipt.basis != history.basis:
                raise PersistenceError(TOOL_SOURCE_RECORD_MISMATCH, "The source is not the current result from the original read.")
            if isinstance(receipt.artifact, DtContext):
                contexts.append(DtContext.model_validate(source_document(receipt.artifact)))
        selected = await self._source_factory(connection, parse_incident_state(source_document(state)), tuple(contexts))
        evaluations = {key: EvaluationInput.model_validate(source_document(value)) for key, value in selected.evaluations.items()}
        queries = {key: ContextQuery.model_validate(source_document(value)) for key, value in selected.queries.items()}
        if write_model_json(state_source_profile(evaluations, queries)) != write_model_json(self._store.profile.source_profile):
            raise PersistenceError("TOOL_SOURCE_SETTINGS_MISMATCH", "The installed source readers do not match the saved settings.")
        if (any(value.state != history.basis for value in evaluations.values())
            or any(query.state != history.basis for query in queries.values())):
            raise PersistenceError(TOOL_SOURCE_RECORD_MISMATCH, "installed source selector is not current")
        await self._store.active(connection, history.basis, lock=lock)
        self._check()
        return StateToolSources(selected.reader, evaluations, selected.context_service, queries, selected.save_context)

    async def commit_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        self._check()
        return await self._store.commit_tool(execution_id, call_id)

    async def execute_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        """Dispatch only the single tool actually requested by the original saved call."""
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if (history.result is None or history.reservation is None or history.tool_reserved is not None
                or history.result.result.call_id != checked_id(call_id)):
                raise PersistenceError("TOOL_REQUEST_REQUIRED", "Check the saved model request and the result of any earlier tool attempt.")
            state = await self._store.active(connection, history.basis)
            ids = await self._receipt_ids(connection, history)
            selectors = await self._selectors(connection, history, state, ids)
            token = len(history.events)
            reserved = await self._store.append(connection, history, SourceToolReserved(
                kind="source_tool_reserved", call_id=history.result.result.call_id, request_ordinal=0,
                observation_receipt_id=role_record_id("tool-production", execution_id, token),
                command_id=role_record_id("tool-command", execution_id, token),
                refresh_receipt_id=role_record_id("tool-refresh", execution_id, token),
            ))
            self._check()
        self._restore_trace(history)
        assert reserved.tool_reserved is not None and reserved.result is not None
        assert reserved.reservation is not None
        original = reserved.result.result
        role = self._request_settings.tool_roles[reserved.admissions[-1].ordinal]
        context = reserved.reservation.request.context
        producer = self

        class Results:
            def result_for(self, call_id: str) -> object | None:
                return original if call_id == original.call_id else None

        class Permissions:
            def authorize(self, actual: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
                producer._check()
                resource = SourceToolSelection.model_validate(arguments).resource_id
                kind = source_tool_resource_kind(tool.name)
                return actual == context and tool in role.allowed_tools and (
                    kind == "dt" and resource in selectors.queries
                    or kind == "sop" and resource in selectors.evaluations
                )

        async def produce(operation: str, arguments: BaseModel) -> SourceToolObservation:
            self._check()
            resource = SourceToolSelection.model_validate(arguments).resource_id
            tool_reservation = reserved.tool_reserved
            assert tool_reservation is not None
            if operation == READ_DIGITAL_TWIN:
                receipt = await self._store.sources.observe_dt(tool_reservation.observation_receipt_id, selectors.queries[resource])
            else:
                receipt = await self._store.sources.observe_sop(
                    tool_reservation.observation_receipt_id, tool_reservation.observation_receipt_id, selectors.evaluations[resource],
                )
            self._check()
            return SourceToolObservation.model_validate({
                "schema_id": SourceToolDataKind.READ,
                "resource_id": resource, "operation": operation, "artifact": receipt.artifact,
            })

        async def sop(actual: RunContext, arguments: BaseModel) -> object:
            return await produce(CHECK_SOP, arguments)

        async def missing(actual: RunContext, arguments: BaseModel) -> object:
            return await produce(CHECK_SOP_MISSING, arguments)

        async def dt(actual: RunContext, arguments: BaseModel) -> object:
            return await produce(READ_DIGITAL_TWIN, arguments)

        registry = ToolRegistry((source_tool_definition(SOP_CHECK_TOOL, sop),
                                 source_tool_definition(SOP_MISSING_FACTS_TOOL, missing),
                                 source_tool_definition(DIGITAL_TWIN_SOURCE_TOOL, dt)))
        executor = ToolExecutor(registry, scope=ToolScope(
            context=context, actor=AgentActor.for_role(role.role_id, role.version),
            basis=StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=reserved.basis), policy=self._store.profile.tool_policy,
            allowed_tools=role.allowed_tools,
        ), permissions=Permissions(), limits=self._store.profile.tool_limits, session=self._trace,
            inference_results=Results())
        offset = len(self._trace.read_trace().events)
        try:
            result = await executor.execute(original.tool_requests[0],
                timeout_ms=self._store.profile.tool_timeout_ms, requesting_call_id=original.call_id,
                request_ordinal=0)
        except asyncio.CancelledError as cancelled:
            observed = executor.cancelled_execution
            if observed is not None:
                try:
                    await self._observe_tool(reserved, observed, offset)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("TOOL_RESULT_SAVE_UNCERTAIN")
            raise
        await self._observe_tool(reserved, result, offset)
        self._check()
        return await self.inspect(execution_id)

    async def _observe_tool(
        self, reserved: ToolEpisodeHistory, actual: ToolExecution | CancelledToolExecution, offset: int,
    ) -> None:
        assert reserved.result is not None
        event = SourceToolObserved(
            kind="source_tool_observed", call_id=reserved.result.result.call_id,
            action_id=actual.action_id, status=actual.status, handler_invoked=actual.handler_invoked,
            error_code=actual.error_code,
            result=None if actual.result is None else SourceToolObservation.model_validate(source_document(actual.result)),
            events=self._trace.read_trace().events[offset:],
        )
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError("TOOL_RESERVATION_CHANGED", "original tool reservation changed")
            await self._store.append(connection, current, event)

    async def refresh(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        """Track one source refresh. Leave an uncertain earlier request unresolved."""
        self._check()
        reserved_history = None
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.result is None or history.result.result.call_id != checked_id(call_id):
                raise PersistenceError(SAVED_TOOL_CALL_MISMATCH, "exact original tool call selector required")
            if history.tool_refreshed is not None:
                return history
            if history.tool_committed is None or history.tool_reserved is None or history.tool_observed is None:
                raise PersistenceError(SOURCE_REFRESH_RECORD_MISMATCH, "confirmed original source command required")
            await self._store.active(connection, history.basis)
            if history.tool_committed.state_receipt_id is None:
                return await self._finish_refresh(connection, history)
            if history.refresh_reservation is not None:
                if history.refresh_observed is not None:
                    return await self._finish_refresh(connection, history)
                actual = await read_observation(connection, history.refresh_reservation.receipt_id)
                if actual is None:
                    raise CommitOutcomeUnknown()
                observed = SourceRefreshObserved(
                    kind="source_refresh_observed", receipt_id=actual.receipt_id,
                    observation=SourceToolObservation.model_validate({
                        "schema_id": SourceToolDataKind.READ,
                        "resource_id": history.refresh_reservation.resource_id,
                        "operation": history.refresh_reservation.operation, "artifact": actual.artifact,
                    }),
                )
                await self._store.refreshed_production(connection, history, observed)
                resolved = await self._store.append(connection, history, observed)
                return await self._finish_refresh(connection, resolved)
            state = await self._store.active(connection, history.basis)
            # After a state change, use context checked for the new state.
            selectors = await self._selectors(connection, history, state, ())
            original = history.tool_observed.result
            assert original is not None
            receipt_id = history.tool_reserved.refresh_receipt_id
            request = (DtRefreshRequest(kind="dt", query=selectors.queries[original.resource_id])
                if original.operation == READ_DIGITAL_TWIN else SopRefreshRequest(
                    kind="sop", evaluation_id=receipt_id, input=selectors.evaluations[original.resource_id]))
            reserved_history = await self._store.append(connection, history, SourceRefreshReserved(
                kind="source_refresh_reserved", call_id=history.tool_reserved.call_id,
                receipt_id=receipt_id, resource_id=original.resource_id,
                operation=original.operation, request=request,
            ))
            self._check()
        assert reserved_history is not None and reserved_history.refresh_reservation is not None
        reserved = reserved_history.refresh_reservation
        async with asyncio.timeout(self._store.profile.tool_timeout_ms / 1000):
            if isinstance(reserved.request, SopRefreshRequest):
                actual = await self._store.sources.observe_sop(reserved.receipt_id,
                    reserved.request.evaluation_id, reserved.request.input)
            else:
                actual = await self._store.sources.observe_dt(reserved.receipt_id, reserved.request.query)
        observed = SourceRefreshObserved(kind="source_refresh_observed", receipt_id=actual.receipt_id,
            observation=SourceToolObservation.model_validate({
                "schema_id": SourceToolDataKind.READ,
                "resource_id": reserved.resource_id, "operation": reserved.operation, "artifact": actual.artifact,
            }))
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, execution_id, lock=True)
            if current.last_hash != reserved_history.last_hash:
                raise PersistenceError(SOURCE_REFRESH_RECORD_MISMATCH, "original refresh reservation changed")
            await self._store.refreshed_production(connection, current, observed)
            resolved = await self._store.append(connection, current, observed)
            return await self._finish_refresh(connection, resolved)

    async def _finish_refresh(self, connection: AsyncConnection, history: ToolEpisodeHistory) -> ToolEpisodeHistory:
        assert history.tool_reserved is not None
        state = await self._store.active(connection, history.basis)
        ids = await self._receipt_ids(connection, history)
        await self._store.sources.load_verified_view_on(connection, ids, history.basis, position="current")
        result = await self._store.append(connection, history, SourceToolRefreshed(
            kind="source_tool_refreshed", call_id=history.tool_reserved.call_id, receipt_ids=ids,
        ))
        await self._selectors(connection, history, state, ids)
        await self._store.sources.load_verified_view_on(connection, ids, history.basis, position="current")
        self._check()
        return result

    def _restore_trace(self, history: ToolEpisodeHistory) -> None:
        if self._restore_role_trace is not None:
            self._restore_role_trace(history)
            return
        observed = tuple(event for entry in history.events
            if isinstance(entry.observation, ToolCallObserved | SourceToolObserved)
            for event in entry.observation.events)
        actual = self._trace.read_trace().events
        if not actual and observed:
            self._trace.restore_completed_prefix(observed)
        elif actual != observed:
            raise PersistenceError(TOOL_TRACE_MISMATCH, "The trace does not match the saved execution.")
