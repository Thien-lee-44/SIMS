"""One actual call per admitted nonterminal episode; no runner or imported observations."""

import asyncio
import json
from collections.abc import Callable

from incident_platform.agents.projections import project_role_state
from incident_platform.agents.responses import RoleResponse
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.state_session import role_actor
from incident_platform.inference.model import InferenceRequest, InferenceResult, Message, RunContext
from incident_platform.inference.port import InferenceAdapter, InferencePort, InMemoryCallRecorder
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.role_episode_history import EpisodeHistory
from incident_platform.persistence.role_episode_records import (
    EpisodeCallObserved,
    EpisodeCallReserved,
    EpisodeProfile,
)
from incident_platform.persistence.role_episode_store import RoleEpisodeStore
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.persistence.transaction import write_transaction


class OwnedRoleEpisodeProducer:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        owner_id: str,
        profile: EpisodeProfile,
        adapter: InferenceAdapter,
        new_call_id: Callable[[], str],
        clock: Callable[[], str],
    ) -> None:
        self._store = RoleEpisodeStore(sources, owner_id=owner_id, profile=profile, clock=clock)
        self._adapter, self._new_call_id = adapter, new_call_id
        self._check()

    def _check(self) -> None:
        self._store.check()
        if self._adapter.provider != self._store.profile.model.provider:
            raise PersistenceError(
                "OWNED_EPISODE_INSTALLATION_DRIFT", "actual provider differs from installed profile"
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
                    "OWNED_EPISODE_PENDING", "one fresh admitted episode required; never redispatch"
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
            if role.role_id not in {"sop_context_retrieval", "planning"} and ids:
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_SCOPE",
                    "this role projection has no source material delivery",
                )
            projection = project_role_state(role, state, session.canonical_evidence)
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
                        + "\nCapability: nonterminal State proposals only; output must be null, no tool calls; "
                        + "episode counters are application-owned.\nResponse JSON Schema: "
                        + json.dumps(RoleResponse.model_json_schema(), sort_keys=True),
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
            if exact_bytes(final_material) != exact_bytes(material):
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_DRIFT", "sources changed before original call reservation"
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
                    cancelled.add_note("OWNED_EPISODE_RESULT_RETENTION_UNCERTAIN")
            raise
        if len(recorder.results) != 1 or recorder.results[0] != result:
            raise PersistenceError("OWNED_EPISODE_RESULT", "actual port observation unavailable")
        await self._observe(reserved, result)
        self._check()
        return result

    async def _observe(self, reserved: EpisodeHistory, result: InferenceResult) -> None:
        async with write_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, reserved.execution.execution_id, lock=True)
            if current.last_hash != reserved.last_hash:
                raise PersistenceError(
                    "OWNED_EPISODE_PROGRESS", "reservation changed before original result"
                )
            await self._store.append(
                connection, current, EpisodeCallObserved(kind="call_observed", result=result)
            )

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> EpisodeHistory:
        self._check()
        return await self._store.consume(execution_id, call_id, command_id)
