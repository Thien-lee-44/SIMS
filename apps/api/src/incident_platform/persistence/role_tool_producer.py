"""Owned same-episode provider and source-tool dispatch; no terminal/benchmark runner."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.projections import project_role_state
from incident_platform.agents.responses import RoleResponse
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession, role_actor
from incident_platform.digital_twin.context_model import ContextQuery, DtContext
from incident_platform.experiments.semantic_payload import PayloadScope
from incident_platform.experiments.source_tool_model import (
    SourceToolObservation,
    SourceToolSelection,
    source_tool_definition,
    source_tool_resource_kind,
)
from incident_platform.experiments.source_tool_profile import state_source_profile
from incident_platform.experiments.state_tool_application import (
    StateToolSources,
)
from incident_platform.inference.model import (
    InferenceRequest,
    InferenceResult,
    Message,
    RunContext,
    ToolDeclaration,
)
from incident_platform.inference.port import InferenceAdapter, InMemoryCallRecorder
from incident_platform.persistence.adaptive_child_records import SingleRoleProfile
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.five_role_records import FiveRoleProfile
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import checked_id, source_document
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_records import (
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
from incident_platform.persistence.role_tool_store import RoleToolStore
from incident_platform.persistence.transaction import write_transaction
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.model import IncidentState
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import CancelledToolExecution, ToolExecution, ToolScope
from incident_platform.tools.source_material import SourceMaterial
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    InputRef,
    RoleRef,
    StateBasis,
)
from incident_platform.tracing.session import TraceSession

RoleSourceSelectionFactory = Callable[
    [AsyncConnection, IncidentState, tuple[DtContext, ...]], Awaitable[StateToolSources]
]


class OwnedRoleToolProducer:
    store_type: ClassVar[type[RoleToolStore]] = RoleToolStore
    response_model: ClassVar[type[BaseModel]] = RoleResponse

    def _roles(self) -> tuple[RoleDefinition, ...]:
        return tool_roles()

    def _tool_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return tool_roles()[history.admissions[-1].ordinal]

    def _projection_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return ROLE_SET[history.admissions[-1].ordinal]

    def _source_delivery(self, role: str) -> bool:
        return role in {"sop_context_retrieval", "planning"}

    def _additional_messages(self, history: ToolEpisodeHistory) -> tuple[Message, ...]:
        return ()

    def _scope(self, history: ToolEpisodeHistory, session: RoleStateSession,
               material: SourceMaterial) -> PayloadScope | None:
        return None

    def _reserve_call(self, history: ToolEpisodeHistory, request: InferenceRequest,
                      ids: tuple[str, ...], material: SourceMaterial,
                      scope: PayloadScope | None) -> ToolCallReserved:
        return ToolCallReserved(kind="call_reserved", request=request,
            source_receipt_ids=ids, material=material,
            source_profile=self._store.profile.source_profile,
            source_read_count=None, source_read_availability="not_instrumented")

    def _prepare_request(self, history: ToolEpisodeHistory, request: InferenceRequest) -> InferenceRequest:
        """Exact default role projection; versioned consumers may install another codec."""
        return request

    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        owner_id: str,
        profile: ToolEpisodeProfile | FiveRoleProfile | NeutralRoleProfile | SingleRoleProfile,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
        clock: Callable[[], str],
        source_factory: RoleSourceSelectionFactory,
        trace: TraceSession,
    ) -> None:
        self._store = self.store_type(sources, owner_id=owner_id, profile=profile, clock=clock)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._source_factory, self._trace = source_factory, trace
        self._check()

    def _check(self) -> None:
        self._store.check()
        if self._trace.snapshot().limits != self._store.profile.trace_limits:
            raise PersistenceError("OWNED_EPISODE_INSTALLATION_DRIFT", "actual trace limits differ")
        if self._adapter.provider != self._store.profile.model.provider:
            raise PersistenceError(
                "OWNED_EPISODE_INSTALLATION_DRIFT", "actual provider differs from installed profile"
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

    async def _publish_owned_history(self, history: ToolEpisodeHistory) -> None:
        """Optional application publication of actual committed history; legacy no-op."""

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
                    "OWNED_EPISODE_PENDING", "one fresh admitted episode required; never redispatch"
                )
            state = await self._store.active(connection, history.basis)
            role = self._roles()[history.admissions[-1].ordinal]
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
            if not self._source_delivery(role.role_id) and ids:
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_SCOPE",
                    "this role projection has no source material delivery",
                )
            projection = project_role_state(self._projection_role(history), state, session.canonical_evidence)
            profile = self._store.profile
            payload_scope = self._scope(history, session, material)
            if self._trace.context_ids != (state.run_id, history.execution.trace_id, state.incident_id):
                raise PersistenceError("OWNED_EPISODE_SCOPE", "actual trace differs from execution")
            request = InferenceRequest(
                call_id=checked_id(self._new_call_id()),
                context=context,
                model=profile.model,
                settings=profile.settings,
                prompt=role.prompt,
                messages=(
                    Message(
                        role="system",
                        content=role.instructions + "\nResponse JSON Schema: "
                        + json.dumps(self.response_model.model_json_schema(), sort_keys=True),
                    ),
                    Message(
                        role="user",
                        content=json.dumps(
                            {
                                "projection": json.loads(projection.json_text),
                                "installed_actor": role_actor(role).model_dump(mode="json"),
                                "permitted_delta_operations": tuple(
                                    op
                                    for op in role.allowed_operations
                                    if op != "increment_routing_counter"
                                ),
                                "source_material": material.model_dump(mode="json"),
                                "source_resources": {"sop": list(selected.evaluations), "dt": list(selected.queries)},
                                **({"payload_scope": payload_scope.model_dump(mode="json")}
                                   if payload_scope is not None else {}),
                            },
                            sort_keys=True,
                        ),
                    ),
                    *self._additional_messages(history),
                ),
                allowed_tools=role.allowed_tools,
                timeout_ms=profile.timeout_ms,
            )
            request = self._prepare_request(history, request)
            reserved = await self._store.append(
                connection,
                history,
                self._reserve_call(history, request, ids, material, payload_scope),
            )
            _, final_material, _ = await self._store.material(connection, state, ids, context)
            if exact_bytes(final_material) != exact_bytes(material):
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_DRIFT", "sources changed before original call reservation"
                )
            await self._selectors(connection, history, state, ids)
            self._check()
        await self._publish_owned_history(reserved)
        self._check()
        self._restore_trace(history)
        offset = len(self._trace.snapshot().events)
        recorder = InMemoryCallRecorder()
        port = TracedInferencePort(self._adapter, limits=self._store.profile.limits, recorder=recorder,
            session=self._trace, clock=lambda: datetime.fromisoformat(self._store.clock()), monotonic=time.monotonic)
        self._check()
        try:
            result = await port.invoke(request, scope=InferenceTraceScope(
                actor=AgentActor(kind="agent", agent_id="owned-role-" + role.role_id,
                    role=RoleRef(role_id=role.role_id, role_version=role.version)),
                basis=StateBasis(kind="incident_state", state=reserved.basis),
                request_input=AvailableInput(status="available", reference=InputRef(
                    input_id=request.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None,
            ))
        except asyncio.CancelledError as cancelled:
            if len(recorder.results) == 1:
                try:
                    await self._observe(reserved, recorder.results[0], offset)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note("OWNED_EPISODE_RESULT_RETENTION_UNCERTAIN")
            raise
        except Exception as failed:
            # Retain a genuine completed provider observation even if trace finishing
            # failed. Its incomplete capture cannot authorize a tool or State command.
            if len(recorder.results) == 1:
                try:
                    await self._observe(reserved, recorder.results[0], offset)
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    failed.add_note("OWNED_EPISODE_RESULT_RETENTION_UNCERTAIN")
            raise
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError("OWNED_EPISODE_RESULT", "actual port observation unavailable")
        await self._observe(reserved, result, offset)
        self._check()
        return result

    async def _observe(self, reserved: ToolEpisodeHistory, result: InferenceResult, offset: int) -> None:
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError(
                    "OWNED_EPISODE_PROGRESS", "reservation changed before original result"
                )
            observed = await self._store.append(
                connection, current, ToolCallObserved(kind="call_observed", result=result, events=self._trace.snapshot().events[offset:])
            )
        await self._publish_owned_history(observed)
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
            elif isinstance(observation, SourceToolObserved) and observation.status == "succeeded":
                assert reserved is not None
                ids.append(reserved.observation_receipt_id)
            elif isinstance(observation, SourceRefreshObserved):
                ids.append(observation.receipt_id)
            elif isinstance(observation, SourceToolRefreshed):
                ids.extend(observation.receipt_ids)
        result = []
        for receipt_id in dict.fromkeys(ids):
            receipt = await _known(connection, receipt_id)
            if receipt is None:
                raise PersistenceError("OWNED_TOOL_SOURCE", "actual production disappeared")
            if receipt.basis == history.basis:
                result.append(receipt_id)
        return tuple(result)

    async def _selectors(self, connection: AsyncConnection, history: ToolEpisodeHistory, state: IncidentState, ids: tuple[str, ...], *, lock: bool = True) -> StateToolSources:
        from incident_platform.state.loader import parse_incident_state
        contexts = []
        for receipt_id in ids:
            receipt = await _known(connection, receipt_id)
            if receipt is None or receipt.basis != history.basis:
                raise PersistenceError("OWNED_TOOL_SOURCE", "source is not current owned production")
            if isinstance(receipt.artifact, DtContext):
                contexts.append(DtContext.model_validate(source_document(receipt.artifact)))
        selected = await self._source_factory(connection, parse_incident_state(source_document(state)), tuple(contexts))
        evaluations = {key: EvaluationInput.model_validate(source_document(value)) for key, value in selected.evaluations.items()}
        queries = {key: ContextQuery.model_validate(source_document(value)) for key, value in selected.queries.items()}
        if exact_bytes(state_source_profile(evaluations, queries)) != exact_bytes(self._store.profile.source_profile):
            raise PersistenceError("OWNED_TOOL_PROFILE", "installed source selectors differ from frozen profile")
        if (any(value.state != history.basis for value in evaluations.values())
            or any(query.state != history.basis for query in queries.values())):
            raise PersistenceError("OWNED_TOOL_SOURCE", "installed source selector is not current")
        await self._store.active(connection, history.basis, lock=lock)
        self._check()
        return StateToolSources(selected.reader, evaluations, selected.context_service, queries, selected.retain_context)

    async def commit_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        self._check()
        return await self._store.commit_tool(execution_id, call_id)

    async def execute_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        """Dispatch only the single tool actually requested by the owned original call."""
        self._check()
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if (history.result is None or history.reservation is None or history.tool_reserved is not None
                or history.result.result.call_id != checked_id(call_id)):
                raise PersistenceError("OWNED_TOOL_PENDING", "fresh original tool request required; never redispatch")
            state = await self._store.active(connection, history.basis)
            ids = await self._receipt_ids(connection, history)
            selectors = await self._selectors(connection, history, state, ids)
            token = len(history.events)
            reserved = await self._store.append(connection, history, SourceToolReserved(
                kind="source_tool_reserved", call_id=history.result.result.call_id, request_ordinal=0,
                observation_receipt_id=identity("tool-production", execution_id, token),
                command_id=identity("tool-command", execution_id, token),
                refresh_receipt_id=identity("tool-refresh", execution_id, token),
            ))
            self._check()
        self._restore_trace(history)
        assert reserved.tool_reserved is not None and reserved.result is not None
        assert reserved.reservation is not None
        original = reserved.result.result
        role = self._tool_role(reserved)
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
            pending = reserved.tool_reserved
            assert pending is not None
            if operation == "dt_retrieve":
                receipt = await self._store.sources.observe_dt(pending.observation_receipt_id, selectors.queries[resource])
            else:
                receipt = await self._store.sources.observe_sop(
                    pending.observation_receipt_id, pending.observation_receipt_id, selectors.evaluations[resource],
                )
            self._check()
            return SourceToolObservation.model_validate({
                "schema_id": "source_tool_observation", "schema_version": "1.0.0",
                "resource_id": resource, "operation": operation, "artifact": receipt.artifact,
            })

        async def sop(actual: RunContext, arguments: BaseModel) -> object:
            return await produce("sop_evaluate", arguments)

        async def missing(actual: RunContext, arguments: BaseModel) -> object:
            return await produce("sop_missing", arguments)

        async def dt(actual: RunContext, arguments: BaseModel) -> object:
            return await produce("dt_retrieve", arguments)

        registry = ToolRegistry((source_tool_definition("source.sop.evaluate", sop),
                                 source_tool_definition("source.sop.missing", missing),
                                 source_tool_definition("source.dt.retrieve", dt)))
        executor = ToolExecutor(registry, scope=ToolScope(
            context=context, actor=AgentActor(kind="agent", agent_id="owned-role-" + role.role_id,
                                             role=RoleRef(role_id=role.role_id, role_version=role.version)),
            basis=StateBasis(kind="incident_state", state=reserved.basis), policy=self._store.profile.tool_policy,
            allowed_tools=role.allowed_tools,
        ), permissions=Permissions(), limits=self._store.profile.tool_limits, session=self._trace,
            inference_results=Results())
        offset = len(self._trace.snapshot().events)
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
                    cancelled.add_note("OWNED_TOOL_RESULT_RETENTION_UNCERTAIN")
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
            events=self._trace.snapshot().events[offset:],
        )
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError("OWNED_TOOL_PROGRESS", "original tool reservation changed")
            await self._store.append(connection, current, event)

    async def refresh(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        """Own one visible source refresh; never dispatch missing uncertain production again."""
        self._check()
        pending = None
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if history.result is None or history.result.result.call_id != checked_id(call_id):
                raise PersistenceError("OWNED_TOOL_CALL", "exact original tool call selector required")
            if history.tool_refreshed is not None:
                return history
            if history.tool_committed is None or history.tool_reserved is None or history.tool_observed is None:
                raise PersistenceError("OWNED_TOOL_REFRESH", "confirmed original source command required")
            await self._store.active(connection, history.basis)
            if history.tool_committed.state_receipt_id is None:
                return await self._finish_refresh(connection, history)
            if history.refresh_reservation is not None:
                if history.refresh_observed is not None:
                    return await self._finish_refresh(connection, history)
                actual = await _known(connection, history.refresh_reservation.receipt_id)
                if actual is None:
                    raise CommitOutcomeUnknown()
                observed = SourceRefreshObserved(
                    kind="source_refresh_observed", receipt_id=actual.receipt_id,
                    observation=SourceToolObservation.model_validate({
                        "schema_id": "source_tool_observation", "schema_version": "1.0.0",
                        "resource_id": history.refresh_reservation.resource_id,
                        "operation": history.refresh_reservation.operation, "artifact": actual.artifact,
                    }),
                )
                await self._store.refreshed_production(connection, history, observed)
                resolved = await self._store.append(connection, history, observed)
                return await self._finish_refresh(connection, resolved)
            state = await self._store.active(connection, history.basis)
            # No stale n-bound context or automatic DT prefetch is carried into n+1.
            selectors = await self._selectors(connection, history, state, ())
            original = history.tool_observed.result
            assert original is not None
            receipt_id = history.tool_reserved.refresh_receipt_id
            request = (DtRefreshRequest(kind="dt", query=selectors.queries[original.resource_id])
                if original.operation == "dt_retrieve" else SopRefreshRequest(
                    kind="sop", evaluation_id=receipt_id, input=selectors.evaluations[original.resource_id]))
            pending = await self._store.append(connection, history, SourceRefreshReserved(
                kind="source_refresh_reserved", call_id=history.tool_reserved.call_id,
                receipt_id=receipt_id, resource_id=original.resource_id,
                operation=original.operation, request=request,
            ))
            self._check()
        assert pending is not None and pending.refresh_reservation is not None
        reserved = pending.refresh_reservation
        async with asyncio.timeout(self._store.profile.tool_timeout_ms / 1000):
            if isinstance(reserved.request, SopRefreshRequest):
                actual = await self._store.sources.observe_sop(reserved.receipt_id,
                    reserved.request.evaluation_id, reserved.request.input)
            else:
                actual = await self._store.sources.observe_dt(reserved.receipt_id, reserved.request.query)
        observed = SourceRefreshObserved(kind="source_refresh_observed", receipt_id=actual.receipt_id,
            observation=SourceToolObservation.model_validate({
                "schema_id": "source_tool_observation", "schema_version": "1.0.0",
                "resource_id": reserved.resource_id, "operation": reserved.operation, "artifact": actual.artifact,
            }))
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, execution_id, lock=True)
            if current.last_hash != pending.last_hash:
                raise PersistenceError("OWNED_TOOL_REFRESH", "original refresh reservation changed")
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
        observed = tuple(event for entry in history.events
            if isinstance(entry.observation, ToolCallObserved | SourceToolObserved)
            for event in entry.observation.events)
        actual = self._trace.snapshot().events
        if not actual and observed:
            self._trace.restore_completed_prefix(observed)
        elif actual != observed:
            raise PersistenceError("OWNED_TOOL_TRACE", "actual observer prefix differs from owned execution")
