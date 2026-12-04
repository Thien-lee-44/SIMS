"""Run one model call for a reserved role."""

import asyncio
import json
from collections.abc import Callable

from incident_platform.agents.responses import RoleResponse
from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.role_input import build_role_input
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.state_session import role_actor
from incident_platform.common.json_bytes import write_model_json
from incident_platform.inference.model import (
    ROLE_INPUT_FIELD,
    InferenceRequest,
    InferenceResult,
    Message,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter, InferencePort, InMemoryCallRecorder
from incident_platform.persistence.errors import (
    ROLE_CALL_NOT_READY,
    ROLE_HISTORY_INVALID,
    ROLE_RESULT_MISSING,
    ROLE_RESULT_SAVE_UNKNOWN,
    ROLE_SETTINGS_CHANGED,
    ROLE_SOURCE_ACCESS_DENIED,
    ROLE_SOURCES_CHANGED,
    PersistenceError,
)
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.roles.role_episode_history import EpisodeHistory
from incident_platform.persistence.roles.role_episode_records import (
    EpisodeCallObserved,
    EpisodeCallReserved,
    EpisodeProfile,
)
from incident_platform.persistence.roles.role_episode_store import RoleEpisodeStore
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.delta import INCREMENT_ROUTING_COUNTER


class RoleEpisodeRunner:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        profile: EpisodeProfile,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
        clock: Callable[[], str],
    ) -> None:
        self._store = RoleEpisodeStore(sources, service_id=service_id, profile=profile, clock=clock)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._check()

    def _check(self) -> None:
        self._store.check()
        if self._adapter.provider != self._store.profile.model.provider:
            raise PersistenceError(
                ROLE_SETTINGS_CHANGED, "The model provider does not match the role settings."
            )

    async def start(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> EpisodeHistory:
        self._check()
        return await self._store.create(execution_id, run_id, incident_id, trace_id)

    async def admit_next(self, execution_id: str) -> EpisodeHistory:
        self._check()
        return await self._store.admit_next(execution_id)

    async def inspect(self, execution_id: str) -> EpisodeHistory:
        self._check()
        return await self._store.inspect(execution_id)

    async def invoke(
        self, execution_id: str, *, source_receipt_ids: tuple[str, ...]
    ) -> InferenceResult:
        """Source IDs are selectors; only actual current ledger production is delivered."""
        self._check()
        ids = tuple(checked_id(value) for value in source_receipt_ids)
        async with write_transaction(self._store.sources.engine) as connection:
            history = await self._store.load(connection, execution_id, lock=True)
            if (
                not history.admissions
                or history.reservation is not None
                or history.consumption is not None
            ):
                raise PersistenceError(
                    ROLE_CALL_NOT_READY,
                    "This role call cannot start. Check the saved role history.",
                )
            state = await self._store.active(connection, history.basis)
            role = ROLE_SET[history.admissions[-1].ordinal]
            context = RunContext(
                run_id=state.run_id,
                incident_id=state.incident_id,
                trace_id=history.execution.trace_id,
                state_version=state.state_version,
                role=role.role_id,
            )
            session, material, _ = await self._store.material(connection, state, ids, context)
            if role.role_id not in {ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING} and ids:
                raise PersistenceError(
                    ROLE_SOURCE_ACCESS_DENIED,
                    "This role cannot receive source records.",
                )
            role_input = build_role_input(role, state, session.stored_evidence)
            profile = self._store.profile
            request = InferenceRequest(
                call_id=checked_id(self._new_call_id()),
                context=context,
                model=profile.model,
                settings=profile.settings,
                prompt=role.prompt,
                messages=(
                    Message(
                        role="system",
                        content=role.instructions
                        + "\nCapability: updates to the current State proposals only; output must be null, no tool calls; "
                        + "the application keeps the counters for this role.\nResponse JSON Schema: "
                        + json.dumps(RoleResponse.model_json_schema(), sort_keys=True),
                    ),
                    Message(
                        role="user",
                        content=json.dumps(
                            {
                                ROLE_INPUT_FIELD: json.loads(role_input.json_text),
                                "installed_actor": role_actor(role).model_dump(mode="json"),
                                "permitted_delta_operations": tuple(
                                    op
                                    for op in role.allowed_operations
                                    if op != INCREMENT_ROUTING_COUNTER
                                ),
                                "source_material": material.model_dump(mode="json"),
                            },
                            sort_keys=True,
                        ),
                    ),
                ),
                allowed_tools=(),
                timeout_ms=profile.timeout_ms,
            )
            reserved = await self._store.append(
                connection,
                history,
                EpisodeCallReserved(
                    kind="call_reserved",
                    request=request,
                    source_receipt_ids=ids,
                    material=material,
                    source_read_count=None,
                    source_read_availability="not_instrumented",
                ),
            )
            _, final_material, _ = await self._store.material(connection, state, ids, context)
            if write_model_json(final_material) != write_model_json(material):
                raise PersistenceError(
                    ROLE_SOURCES_CHANGED, "The sources changed before the model call was saved."
                )
            self._check()
        recorder = InMemoryCallRecorder()
        port = InferencePort(self._adapter, limits=self._store.profile.limits, recorder=recorder)
        self._check()
        try:
            result = await port.invoke(request)
        except asyncio.CancelledError as cancelled:
            if len(recorder.results) == 1:
                try:
                    await self._observe(reserved, recorder.results[0])
                except (PersistenceError, ValueError, asyncio.CancelledError):
                    cancelled.add_note(ROLE_RESULT_SAVE_UNKNOWN)
            raise
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError(ROLE_RESULT_MISSING, "The original model result is missing.")
        await self._observe(reserved, result)
        self._check()
        return result

    async def _observe(self, reserved: EpisodeHistory, result: InferenceResult) -> None:
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError(
                    ROLE_HISTORY_INVALID, "The saved call changed before its result arrived."
                )
            await self._store.append(
                connection, current, EpisodeCallObserved(kind="call_observed", result=result)
            )

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> EpisodeHistory:
        self._check()
        return await self._store.consume(execution_id, call_id, command_id)
