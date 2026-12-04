"""Save the role step and its state changes in the same transaction."""

from collections.abc import Callable
from typing import Literal

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import DtGate, RoleProposal, SopGate
from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.inference.model import RunContext
from incident_platform.persistence.associations import (
    AuditArtifact,
    artifact_identity,
    association_from_row,
    association_row,
    state_source_reader,
)
from incident_platform.persistence.decisions.final_decision_commands import _current
from incident_platform.persistence.errors import (
    ROLE_CALL_LIMIT_REACHED,
    ROLE_CHANGE_RECORD_MISMATCH,
    ROLE_EXECUTION_ID_CONFLICT,
    ROLE_EXECUTION_MISSING,
    ROLE_EXECUTION_SETTINGS_MISMATCH,
    ROLE_RECORD_INDEX_MISMATCH,
    ROLE_REPLY_USE_CONFLICT,
    ROLE_SETTINGS_CHANGED,
    ROLE_SOURCE_READ_LIMIT_REACHED,
    ROLE_SOURCES_CHANGED,
    ROLE_START_STATE_INVALID,
    ROLE_STATE_CHANGED,
    ROLE_STEPS_COMPLETE,
    SAVED_ROLE_CALL_MISMATCH,
    PersistenceError,
)
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import (
    checked_id,
    document_bytes,
    source_document,
)
from incident_platform.persistence.roles.role_episode_history import EpisodeHistory, replay_episodes
from incident_platform.persistence.roles.role_episode_records import (
    SCHEDULE,
    EpisodeAdmitted,
    EpisodeCallObserved,
    EpisodeCallReserved,
    EpisodeEvent,
    EpisodeExecution,
    EpisodeProfile,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import digest, role_record_id
from incident_platform.persistence.roles.role_history_store import _stored
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.source_interfaces import SopEvaluationReader
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    RETRIEVAL_COUNTER,
    STATE_DELTA_KIND,
    IncrementRoutingCounter,
    StateDelta,
)
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE, apply_state_delta
from incident_platform.tools.checked_state_sources import (
    SourceMaterial,
    SourceMaterialPolicy,
    SourceSelection,
)


class _NoEvaluations:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None


async def open_role_source_session(
    connection: AsyncConnection, sources: SourceObservationStore, state: IncidentState,
    receipt_ids: tuple[str, ...], limits: SourceMaterialPolicy, *,
    position: Literal["current", "historical"] = "current",
) -> tuple[RoleStateSession, SourceSelection, dict[EvaluationRef | DtContextArtifactRef, AuditArtifact]]:
    """Use the same source readers to check the run."""
    if len(receipt_ids) > limits.max_evaluations + limits.max_contexts:
        raise PersistenceError(
            "ROLE_SOURCE_SELECTION_TOO_LARGE",
            "The number of selected source reads exceeds the limit in the run settings.",
        )
    ids = tuple(checked_id(r) for r in receipt_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate source receipt identity")
    basis = bind_incident_state(state)
    reader = await state_source_reader(connection, state, (), sources._resolver)
    no_evaluations: SopEvaluationReader = _NoEvaluations()
    evaluation_reader: SopEvaluationReader
    context_service = None
    artifacts: dict[EvaluationRef | DtContextArtifactRef, AuditArtifact] = {}
    if ids:
        view = await sources.load_verified_view_on(
            connection, ids, basis, position=position
        )
        for rid in ids:
            receipt = await read_observation(connection, rid)
            if receipt is None or receipt.basis != basis:
                raise PersistenceError(
                    "CURRENT_ROLE_SOURCE_READ_REQUIRED", "current actual source production required"
                )
            artifacts[receipt.reference] = receipt.artifact
        source_reader = view.sop_reader or reader
        evaluation_reader = view.evaluation_reader
        context_service = view.context_service
    else:
        source_reader, evaluation_reader = reader, no_evaluations
    evidence = {key: load_evidence_json(raw) for key, raw in reader._evidence.items()}
    session = RoleStateSession(
        state,
        evidence,
        source_reader=source_reader,
        evaluation_reader=evaluation_reader,
        context_service=context_service,
        source_material_policy=limits,
    )
    selected = SourceSelection(
        schema_id="state_source_selection",
        state=basis,
        evaluations=tuple(r for r in artifacts if isinstance(r, EvaluationRef)),
        contexts=tuple(r for r in artifacts if isinstance(r, DtContextArtifactRef)),
    )
    return session, selected, artifacts



async def consume_role_proposals_on(
    connection: AsyncConnection, state_store: PostgresStore, session: RoleStateSession,
    material: SourceMaterial, artifacts: dict[EvaluationRef | DtContextArtifactRef, AuditArtifact],
    proposals: tuple[RoleProposal, ...], role: RoleDefinition, command_id: str,
) -> tuple[str, ...]:
    """Use the same checks when applying a proposal. The caller loads the original reply."""
    session.begin(role)
    receipts = []
    for ordinal, proposal in enumerate(proposals):
        if any(
            isinstance(change, IncrementRoutingCounter) for change in proposal.delta.changes
        ):
            raise PersistenceError(
                "ROLE_COUNTER_UPDATE_DENIED",
                "Only the service that starts a role may update its counters.",
            )
        before = bind_incident_state(session.current_state)
        artifact = (
            artifacts.get(proposal.gate.evaluation)
            if isinstance(proposal.gate, SopGate)
            else artifacts.get(proposal.gate.context)
            if isinstance(proposal.gate, DtGate)
            else None
        )
        receipt_id = role_record_id("proposal", command_id, ordinal)

        async def transition(
            conn: AsyncConnection,
            current: IncidentState,
            selected: RoleProposal = proposal,
            source: AuditArtifact | None = artifact,
        ) -> tuple[IncidentState, AuditArtifact | None]:
            if bind_incident_state(current) != bind_incident_state(session.current_state):
                raise PersistenceError(
                    ROLE_STATE_CHANGED, "response chain differs from incident state"
                )
            session.accept(selected, role, source_scope=material.selection)
            return session.current_state, source

        await state_store._commit_on(
            connection,
            before,
            proposal.delta,
            receipt_id,
            transition,
            lambda row: row is None,
        )
        receipts.append(receipt_id)
    return tuple(receipts)


class RoleEpisodeStore:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        profile: EpisodeProfile,
        clock: Callable[[], str],
    ) -> None:
        self.sources, self.service_id = sources, checked_id(service_id)
        self.profile = EpisodeProfile.model_validate(source_document(profile))
        self._profile_bytes = write_model_json(self.profile)
        self._state = PostgresStore(sources.engine)
        self.clock = clock

    def check(self) -> None:
        if (
            write_model_json(EpisodeProfile.model_validate(source_document(self.profile)))
            != self._profile_bytes
        ):
            raise PersistenceError(
                ROLE_SETTINGS_CHANGED, "The role settings changed."
            )

    async def load(
        self, connection: AsyncConnection, execution_id: str, *, lock: bool
    ) -> EpisodeHistory:
        self.check()
        query = select(role_episode_executions).where(
            role_episode_executions.c.execution_id == checked_id(execution_id)
        )
        row = (
            (await connection.execute(query.with_for_update() if lock else query))
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise PersistenceError(ROLE_EXECUTION_MISSING, "The saved role execution is required.")
        header = _stored(row, EpisodeExecution)
        if (
            header.execution_id,
            header.initial_basis.run_id,
            header.initial_basis.incident_id,
            header.initial_basis.state_version,
        ) != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"]):
            raise PersistenceError(ROLE_RECORD_INDEX_MISMATCH, "header index differs from document")
        if header.service_id != self.service_id or write_model_json(header.profile) != self._profile_bytes:
            raise PersistenceError(
                ROLE_EXECUTION_SETTINGS_MISMATCH, "The saved run differs from the installed run or profile."
            )
        rows = (
            (
                await connection.execute(
                    select(role_episode_events)
                    .where(role_episode_events.c.execution_id == execution_id)
                    .order_by(role_episode_events.c.sequence)
                )
            )
            .mappings()
            .all()
        )
        events = tuple(_stored(row, EpisodeEvent) for row in rows)
        if any(
            (e.execution_id, e.sequence) != (r["execution_id"], r["sequence"])
            for e, r in zip(events, rows, strict=True)
        ):
            raise PersistenceError(ROLE_RECORD_INDEX_MISMATCH, "event index differs from document")
        result = replay_episodes(header, events)
        await self._verify_receipts(connection, result)
        self.check()
        return result

    async def _verify_receipts(self, connection: AsyncConnection, history: EpisodeHistory) -> None:
        """Actual receipt joins, never event/hash declarations used as State authority."""
        for index, event in enumerate(history.events):
            observed = event.observation
            if isinstance(observed, EpisodeAdmitted) and observed.counter_receipt_id is not None:
                receipt = await self._state._receipt(connection, observed.counter_receipt_id)
                if (
                    receipt is None
                    or receipt.before != observed.before
                    or receipt.after != observed.after
                    or receipt.delta.actor.kind != "service"
                    or receipt.delta.actor.actor_id != self.service_id
                    or len(receipt.delta.changes) != 1
                    or receipt.delta.changes[0]
                    != IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=RETRIEVAL_COUNTER)
                ):
                    raise PersistenceError(
                        ROLE_CHANGE_RECORD_MISMATCH, "actual admission counter receipt differs"
                    )
            elif isinstance(observed, ResponseConsumed):
                prefix = replay_episodes(history.execution, history.events[:index])
                response = prefix.response()
                before = observed.before
                for proposal, receipt_id in zip(
                    response.proposals, observed.proposal_receipt_ids, strict=True
                ):
                    receipt = await self._state._receipt(connection, receipt_id)
                    if (
                        receipt is None
                        or receipt.before != before
                        or document_bytes(receipt.delta) != document_bytes(proposal.delta)
                    ):
                        raise PersistenceError(
                            ROLE_CHANGE_RECORD_MISMATCH,
                            "actual response receipt differs from original proposal",
                        )
                    audit_row = await association_row(connection, receipt)
                    gate = proposal.gate
                    if isinstance(gate, SopGate | DtGate):
                        if audit_row is None or prefix.reservation is None:
                            raise PersistenceError(
                                ROLE_CHANGE_RECORD_MISMATCH,
                                "source proposal lost original accepted audit",
                            )
                        audit = association_from_row(audit_row)
                        reference = gate.evaluation if isinstance(gate, SopGate) else gate.context
                        if (
                            artifact_identity(audit)[1] != reference
                            or artifact_identity(audit)[2] != receipt.before
                        ):
                            raise PersistenceError(
                                ROLE_CHANGE_RECORD_MISMATCH,
                                "source audit differs from original gate/basis",
                            )
                        produced = [
                            await read_observation(connection, rid)
                            for rid in prefix.reservation.source_receipt_ids
                        ]
                        if not any(
                            p is not None
                            and artifact_identity(p.artifact)[0] == artifact_identity(audit)[0]
                            for p in produced
                        ):
                            raise PersistenceError(
                                ROLE_CHANGE_RECORD_MISMATCH,
                                "The accepted audit is missing its link to the original source read.",
                            )
                    elif audit_row is not None:
                        raise PersistenceError(
                            ROLE_CHANGE_RECORD_MISMATCH,
                            "domain proposal cannot acquire source audit authority",
                        )
                    before = receipt.after
                if before != observed.after:
                    raise PersistenceError(
                        ROLE_CHANGE_RECORD_MISMATCH, "response final State differs from actual receipts"
                    )

    async def inspect(self, execution_id: str) -> EpisodeHistory:
        async with read_transaction(self.sources.engine) as connection:
            return await self.load(connection, execution_id, lock=False)

    async def active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise PersistenceError(
                ROLE_STATE_CHANGED, "original episode State is no longer current"
            )
        return state

    async def append(
        self,
        connection: AsyncConnection,
        history: EpisodeHistory,
        observation: EpisodeAdmitted | EpisodeCallReserved | EpisodeCallObserved | ResponseConsumed,
    ) -> EpisodeHistory:
        event = EpisodeEvent(
            schema_id=RoleRecordKind.BASIC_STEP,
            execution_id=history.execution.execution_id,
            sequence=len(history.events),
            previous_hash=history.last_hash,
            observation=observation,
        )
        result = replay_episodes(history.execution, (*history.events, event))
        raw = write_model_json(event)
        await connection.execute(
            insert(role_episode_events).values(
                execution_id=event.execution_id,
                sequence=event.sequence,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
        )
        self.check()
        return result

    async def create(
        self, execution_id: str, run_id: str, incident_id: str, trace_id: str
    ) -> EpisodeHistory:
        self.check()
        execution_id, trace_id = checked_id(execution_id), checked_id(trace_id)
        async with write_transaction(self.sources.engine) as connection:
            existing = (
                (
                    await connection.execute(
                        select(role_episode_executions).where(
                            role_episode_executions.c.execution_id == execution_id
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if existing is not None:
                known = await self.load(connection, execution_id, lock=True)
                if (
                    known.execution.initial_basis.run_id,
                    known.execution.initial_basis.incident_id,
                    known.execution.trace_id,
                ) != (run_id, incident_id, trace_id):
                    raise PersistenceError(
                        ROLE_EXECUTION_ID_CONFLICT, "execution has another original scope"
                    )
                return known
            state = await _current(
                connection, checked_id(run_id), checked_id(incident_id), lock=True
            )
            if (
                not isinstance(state, IncidentState)
                or state.routing_metadata.retrieval_count
                or state.routing_metadata.replan_count
            ):
                raise PersistenceError(
                    ROLE_START_STATE_INVALID, "Start with an active incident without earlier routing steps."
                )
            header = EpisodeExecution(
                schema_id=RoleRecordKind.BASIC_RUN,
                execution_id=execution_id,
                service_id=self.service_id,
                trace_id=trace_id,
                initial_basis=bind_incident_state(state),
                profile=self.profile,
                profile_hash=digest(self._profile_bytes),
            )
            raw = write_model_json(header)
            await connection.execute(
                insert(role_episode_executions).values(
                    execution_id=execution_id,
                    run_id=run_id,
                    incident_id=incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            self.check()
        return replay_episodes(header, ())

    async def admit_next(self, execution_id: str) -> EpisodeHistory:
        async with write_transaction(self.sources.engine) as connection:
            history = await self.load(connection, execution_id, lock=True)
            if history.admissions and history.consumption is None:
                return history
            ordinal = len(history.admissions)
            if ordinal >= len(SCHEDULE):
                raise PersistenceError(
                    ROLE_STEPS_COMPLETE, "All scheduled role steps have finished."
                )
            state = await self.active(connection, history.basis)
            if history.provider_calls >= self.profile.run_limits.max_agent_calls:
                raise PersistenceError(ROLE_CALL_LIMIT_REACHED, "actual call budget exhausted")
            episode_id = role_record_id("episode", execution_id, ordinal)
            receipt_id = None
            after = history.basis
            if SCHEDULE[ordinal] == ROLE_SOP_CONTEXT_RETRIEVAL:
                if state.routing_metadata.retrieval_count >= self.profile.run_limits.max_retrievals:
                    raise PersistenceError(
                        ROLE_SOURCE_READ_LIMIT_REACHED, "retrieval admission budget exhausted"
                    )
                receipt_id = role_record_id("admission", execution_id, ordinal)
                delta = StateDelta.model_validate(
                    {
                        "schema_id": STATE_DELTA_KIND,
                        "delta_id": receipt_id,
                        "run_id": state.run_id,
                        "incident_id": state.incident_id,
                        "from_state_version": state.state_version,
                        "to_state_version": state.state_version + 1,
                        "actor": {"kind": "service", "actor_id": self.service_id, "role": None},
                        "cause": "Start the fixed retrieval role step.",
                        "created_at": self.clock(),
                        "change_rule": OPEN_INCIDENT_CHANGE_RULE,
                        "references": {
                            "evidence_refs": [],
                            "sop_refs": [],
                            "digital_twin_refs": [],
                        },
                        "changes": [{"op": INCREMENT_ROUTING_COUNTER, "counter": RETRIEVAL_COUNTER}],
                    }
                )

                async def transition(
                    conn: AsyncConnection, current: IncidentState
                ) -> tuple[IncidentState, AuditArtifact | None]:
                    return apply_state_delta(current, delta), None

                receipt = await self._state._commit_on(
                    connection,
                    history.basis,
                    delta,
                    receipt_id,
                    transition,
                    lambda row: row is None,
                )
                after = receipt.after
            return await self.append(
                connection,
                history,
                EpisodeAdmitted(
                    kind="episode_admitted",
                    episode_id=episode_id,
                    ordinal=ordinal,
                    before=history.basis,
                    after=after,
                    counter_receipt_id=receipt_id,
                ),
            )

    async def session(
        self, connection: AsyncConnection, state: IncidentState, receipt_ids: tuple[str, ...], *,
        position: Literal["current", "historical"] = "current",
    ) -> tuple[RoleStateSession, SourceSelection, dict[EvaluationRef | DtContextArtifactRef, AuditArtifact]]:
        return await open_role_source_session(
            connection, self.sources, state, receipt_ids,
            self.profile.resources.source_material_policy, position=position,
        )

    async def material(
        self,
        connection: AsyncConnection,
        state: IncidentState,
        receipt_ids: tuple[str, ...],
        context: RunContext,
        *,
        position: Literal["current", "historical"] = "current",
    ) -> tuple[
        RoleStateSession, SourceMaterial, dict[EvaluationRef | DtContextArtifactRef, AuditArtifact]
    ]:
        session, selected, artifacts = await self.session(
            connection, state, receipt_ids, position=position
        )
        material = await session.source_factory.load_checked_sources(state, selected, context, selected)
        self.check()
        return session, material, artifacts

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> EpisodeHistory:
        call_id, command_id = checked_id(call_id), checked_id(command_id)
        async with write_transaction(self.sources.engine) as connection:
            history = await self.load(connection, execution_id, lock=True)
            for event in history.events:
                old = event.observation
                if isinstance(old, ResponseConsumed) and (
                    old.call_id == call_id or old.command_id == command_id
                ):
                    if (old.call_id, old.command_id) != (call_id, command_id):
                        raise PersistenceError(
                            ROLE_REPLY_USE_CONFLICT,
                            "another original response consumption exists",
                        )
                    return history
            response = history.response()
            assert history.reservation is not None and history.result is not None
            if history.result.result.call_id != call_id:
                raise PersistenceError(
                    SAVED_ROLE_CALL_MISMATCH, "Use the original saved role call."
                )
            state = await self.active(connection, history.basis)
            session, material, artifacts = await self.material(
                connection,
                state,
                history.reservation.source_receipt_ids,
                history.reservation.request.context,
            )
            if write_model_json(material) != write_model_json(history.reservation.material):
                raise PersistenceError(
                    ROLE_SOURCES_CHANGED, "The source records sent with the call changed."
                )
            role = ROLE_SET[history.admissions[-1].ordinal]
            receipts = await consume_role_proposals_on(
                connection, self._state, session, material, artifacts, response.proposals, role, command_id,
            )
            result = await self.append(
                connection,
                history,
                ResponseConsumed(
                    kind="response_consumed",
                    command_id=command_id,
                    call_id=call_id,
                    before=history.basis,
                    after=bind_incident_state(session.current_state),
                    proposal_receipt_ids=tuple(receipts),
                ),
            )
            # Keep source basis n without pretending it is the new current State.
            _, final_material, _ = await self.material(
                connection,
                state,
                history.reservation.source_receipt_ids,
                history.reservation.request.context,
                position="historical",
            )
            if write_model_json(final_material) != write_model_json(material):
                raise PersistenceError(
                    ROLE_SOURCES_CHANGED,
                    "source material changed during response publication",
                )
            self.check()
            return result
