"""Owned episode progression and whole-response State commands on one transaction."""

from collections.abc import Callable
from hashlib import sha256
from typing import Literal

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import DtGate, RoleProposal, SopGate
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession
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
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import (
    checked_id,
    document_bytes,
    source_document,
    storage_digest,
)
from incident_platform.persistence.role_episode_history import EpisodeHistory, replay_episodes
from incident_platform.persistence.role_episode_records import (
    SCHEDULE,
    EpisodeAdmitted,
    EpisodeCallObserved,
    EpisodeCallReserved,
    EpisodeEvent,
    EpisodeExecution,
    EpisodeProfile,
    ResponseConsumed,
)
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.store import PostgresStore
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.source_context import EvaluationOwner
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import IncrementRoutingCounter, StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION, apply_state_delta
from incident_platform.tools.source_material import (
    SourceMaterial,
    SourceMaterialPolicy,
    SourceSelection,
)


def identity(kind: str, execution: str, ordinal: int) -> str:
    return kind + "-" + sha256(f"{execution}:{ordinal}".encode()).hexdigest()


class _NoEvaluations:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None


async def owned_role_source_session(
    connection: AsyncConnection, sources: SourceObservationStore, state: IncidentState,
    receipt_ids: tuple[str, ...], limits: SourceMaterialPolicy, *,
    position: Literal["current", "historical"] = "current",
) -> tuple[RoleStateSession, SourceSelection, dict[EvaluationRef | DtContextArtifactRef, AuditArtifact]]:
    """Shared actual source ownership, not a profile/receipt authority adapter."""
    if len(receipt_ids) > limits.max_evaluations + limits.max_contexts:
        raise PersistenceError(
            "OWNED_EPISODE_SOURCE_LIMIT",
            "selected source receipts exceed frozen preparation bounds",
        )
    ids = tuple(checked_id(r) for r in receipt_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate source receipt identity")
    basis = bind_incident_state(state)
    reader = await state_source_reader(connection, state, (), sources._resolver)
    owner: EvaluationOwner = _NoEvaluations()
    evaluation_owner: EvaluationOwner
    context_service = None
    artifacts: dict[EvaluationRef | DtContextArtifactRef, AuditArtifact] = {}
    if ids:
        view = await sources.load_verified_view_on(
            connection, ids, basis, position=position
        )
        for rid in ids:
            receipt = await _known(connection, rid)
            if receipt is None or receipt.basis != basis:
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE", "current actual source production required"
                )
            artifacts[receipt.reference] = receipt.artifact
        source_reader = view.sop_reader or reader
        evaluation_owner = view.evaluation_owner
        context_service = view.context_service
    else:
        source_reader, evaluation_owner = reader, owner
    evidence = {key: load_evidence_json(raw) for key, raw in reader._evidence.items()}
    session = RoleStateSession(
        state,
        evidence,
        source_reader=source_reader,
        evaluation_owner=evaluation_owner,
        context_service=context_service,
        source_material_policy=limits,
    )
    selected = SourceSelection(
        schema_id="state_source_selection",
        schema_version="1.0.0",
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
    """Shared atomic proposal guards; the calling owner resolves the original response."""
    session.begin(role)
    receipts = []
    for ordinal, proposal in enumerate(proposals):
        if any(
            isinstance(change, IncrementRoutingCounter) for change in proposal.delta.changes
        ):
            raise PersistenceError(
                "OWNED_EPISODE_COUNTER_DENIED",
                "only installed admission owns episode counters",
            )
        before = bind_incident_state(session.current_state)
        artifact = (
            artifacts.get(proposal.gate.evaluation)
            if isinstance(proposal.gate, SopGate)
            else artifacts.get(proposal.gate.context)
            if isinstance(proposal.gate, DtGate)
            else None
        )
        receipt_id = identity("proposal", command_id, ordinal)

        async def transition(
            conn: AsyncConnection,
            current: IncidentState,
            selected: RoleProposal = proposal,
            source: AuditArtifact | None = artifact,
        ) -> tuple[IncidentState, AuditArtifact | None]:
            if bind_incident_state(current) != bind_incident_state(session.current_state):
                raise PersistenceError(
                    "OWNED_EPISODE_STALE", "response chain differs from canonical State"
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
        owner_id: str,
        profile: EpisodeProfile,
        clock: Callable[[], str],
    ) -> None:
        self.sources, self.owner_id = sources, checked_id(owner_id)
        self.profile = EpisodeProfile.model_validate(source_document(profile))
        self._profile_bytes = exact_bytes(self.profile)
        self._state = PostgresStore(sources.engine)
        self.clock = clock

    def check(self) -> None:
        if (
            exact_bytes(EpisodeProfile.model_validate(source_document(self.profile)))
            != self._profile_bytes
        ):
            raise PersistenceError(
                "OWNED_EPISODE_INSTALLATION_DRIFT", "installed episode profile changed"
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
            raise PersistenceError("OWNED_EPISODE_MISSING", "actual owned execution required")
        header = _stored(row, EpisodeExecution)
        if (
            header.execution_id,
            header.initial_basis.run_id,
            header.initial_basis.incident_id,
            header.initial_basis.state_version,
        ) != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"]):
            raise PersistenceError("OWNED_EPISODE_STORAGE", "header index differs from document")
        if header.owner_id != self.owner_id or exact_bytes(header.profile) != self._profile_bytes:
            raise PersistenceError(
                "OWNED_EPISODE_OWNER", "execution differs from installed owner/profile"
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
            raise PersistenceError("OWNED_EPISODE_STORAGE", "event index differs from document")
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
                    or receipt.delta.actor.actor_id != self.owner_id
                    or len(receipt.delta.changes) != 1
                    or receipt.delta.changes[0]
                    != IncrementRoutingCounter(op="increment_routing_counter", counter="retrieval")
                ):
                    raise PersistenceError(
                        "OWNED_EPISODE_RECEIPT", "actual admission counter receipt differs"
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
                            "OWNED_EPISODE_RECEIPT",
                            "actual response receipt differs from original proposal",
                        )
                    audit_row = await association_row(connection, receipt)
                    gate = proposal.gate
                    if isinstance(gate, SopGate | DtGate):
                        if audit_row is None or prefix.reservation is None:
                            raise PersistenceError(
                                "OWNED_EPISODE_RECEIPT",
                                "source proposal lost original accepted audit",
                            )
                        audit = association_from_row(audit_row)
                        reference = gate.evaluation if isinstance(gate, SopGate) else gate.context
                        if (
                            artifact_identity(audit)[1] != reference
                            or artifact_identity(audit)[2] != receipt.before
                        ):
                            raise PersistenceError(
                                "OWNED_EPISODE_RECEIPT",
                                "source audit differs from original gate/basis",
                            )
                        produced = [
                            await _known(connection, rid)
                            for rid in prefix.reservation.source_receipt_ids
                        ]
                        if not any(
                            p is not None
                            and artifact_identity(p.artifact)[0] == artifact_identity(audit)[0]
                            for p in produced
                        ):
                            raise PersistenceError(
                                "OWNED_EPISODE_RECEIPT",
                                "accepted audit lacks original production ownership",
                            )
                    elif audit_row is not None:
                        raise PersistenceError(
                            "OWNED_EPISODE_RECEIPT",
                            "domain proposal cannot acquire source audit authority",
                        )
                    before = receipt.after
                if before != observed.after:
                    raise PersistenceError(
                        "OWNED_EPISODE_RECEIPT", "response final State differs from actual receipts"
                    )

    async def inspect(self, execution_id: str) -> EpisodeHistory:
        async with read_transaction(self.sources.engine) as connection:
            return await self.load(connection, execution_id, lock=False)

    async def active(self, connection: AsyncConnection, basis: StateBinding) -> IncidentState:
        state = await _current(connection, basis.run_id, basis.incident_id, lock=True)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise PersistenceError(
                "OWNED_EPISODE_STALE", "original episode State is no longer current"
            )
        return state

    async def append(
        self,
        connection: AsyncConnection,
        history: EpisodeHistory,
        observation: EpisodeAdmitted | EpisodeCallReserved | EpisodeCallObserved | ResponseConsumed,
    ) -> EpisodeHistory:
        event = EpisodeEvent(
            schema_id="owned_role_episode_event",
            schema_version="1.0.0",
            execution_id=history.execution.execution_id,
            sequence=len(history.events),
            previous_hash=history.last_hash,
            observation=observation,
        )
        result = replay_episodes(history.execution, (*history.events, event))
        raw = exact_bytes(event)
        await connection.execute(
            insert(role_episode_events).values(
                execution_id=event.execution_id,
                sequence=event.sequence,
                document=raw,
                storage_sha256=storage_digest(raw),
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
                        "OWNED_EPISODE_ID_CONFLICT", "execution has another original scope"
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
                    "OWNED_EPISODE_INITIAL_STATE", "fresh active zero-episode State required"
                )
            header = EpisodeExecution(
                schema_id="owned_role_episode_execution",
                schema_version="1.0.0",
                execution_id=execution_id,
                owner_id=self.owner_id,
                trace_id=trace_id,
                initial_basis=bind_incident_state(state),
                profile=self.profile,
                profile_hash=digest(self._profile_bytes),
            )
            raw = exact_bytes(header)
            await connection.execute(
                insert(role_episode_executions).values(
                    execution_id=execution_id,
                    run_id=run_id,
                    incident_id=incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=storage_digest(raw),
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
                    "OWNED_EPISODE_COMPLETE", "bounded nonterminal schedule ended"
                )
            state = await self.active(connection, history.basis)
            if history.provider_calls >= self.profile.bounds.max_agent_calls:
                raise PersistenceError("OWNED_EPISODE_CALL_LIMIT", "actual call budget exhausted")
            episode_id = identity("episode", execution_id, ordinal)
            receipt_id = None
            after = history.basis
            if SCHEDULE[ordinal] == "sop_context_retrieval":
                if state.routing_metadata.retrieval_count >= self.profile.bounds.max_retrievals:
                    raise PersistenceError(
                        "OWNED_EPISODE_RETRIEVAL_LIMIT", "retrieval admission budget exhausted"
                    )
                receipt_id = identity("admission", execution_id, ordinal)
                delta = StateDelta.model_validate(
                    {
                        "schema_id": "state_delta",
                        "schema_version": "1.0.0",
                        "delta_id": receipt_id,
                        "run_id": state.run_id,
                        "incident_id": state.incident_id,
                        "from_state_version": state.state_version,
                        "to_state_version": state.state_version + 1,
                        "actor": {"kind": "service", "actor_id": self.owner_id, "role": None},
                        "cause": "Owned fixed retrieval-role episode admission.",
                        "created_at": self.clock(),
                        "transition_rules_version": TRANSITION_RULES_VERSION,
                        "references": {
                            "evidence_refs": [],
                            "sop_refs": [],
                            "digital_twin_refs": [],
                        },
                        "changes": [{"op": "increment_routing_counter", "counter": "retrieval"}],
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
        return await owned_role_source_session(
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
        material = await session.source_factory.materialize(state, selected, context, selected)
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
                            "OWNED_EPISODE_COMMAND_CONFLICT",
                            "another original response consumption exists",
                        )
                    return history
            response = history.response()
            assert history.reservation is not None and history.result is not None
            if history.result.result.call_id != call_id:
                raise PersistenceError(
                    "OWNED_EPISODE_CALL_MISMATCH", "original owned call required"
                )
            state = await self.active(connection, history.basis)
            session, material, artifacts = await self.material(
                connection,
                state,
                history.reservation.source_receipt_ids,
                history.reservation.request.context,
            )
            if exact_bytes(material) != exact_bytes(history.reservation.material):
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_DRIFT", "original delivered source material changed"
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
            # Retain source basis n without pretending it is the new current State.
            _, final_material, _ = await self.material(
                connection,
                state,
                history.reservation.source_receipt_ids,
                history.reservation.request.context,
                position="historical",
            )
            if exact_bytes(final_material) != exact_bytes(material):
                raise PersistenceError(
                    "OWNED_EPISODE_SOURCE_DRIFT",
                    "source material changed during response publication",
                )
            self.check()
            return result
