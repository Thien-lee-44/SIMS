"""Separate exact tool-episode ownership using shared State/source command primitives."""

from collections.abc import Callable, Sequence
from typing import ClassVar, Literal

import rfc8785
from sqlalchemy import insert, select
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.responses import DtGate, SopGate
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.contracts.artifact_references import DtContextArtifactRef, EvaluationRef
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context_model import ContextQuery
from incident_platform.experiments.source_tool_model import (
    SourceToolSelection,
    source_tool_operation,
)
from incident_platform.experiments.source_tool_profile import state_source_profile
from incident_platform.inference.model import RunContext
from incident_platform.persistence.adaptive_child_records import (
    SingleRoleEvent,
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.associations import (
    AuditArtifact,
    artifact_identity,
    association_from_row,
    association_row,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_records import (
    FiveRoleEvent,
    FiveRoleExecution,
    FiveRoleObservation,
    FiveRoleProfile,
)
from incident_platform.persistence.neutral_role_records import (
    NeutralRoleEvent,
    NeutralRoleExecution,
    NeutralRoleProfile,
)
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.records import (
    checked_id,
    document_bytes,
    source_document,
    storage_digest,
)
from incident_platform.persistence.role_episode_records import (
    EpisodeAdmitted,
    ResponseConsumed,
)
from incident_platform.persistence.role_episode_store import (
    consume_role_proposals_on,
    identity,
    owned_role_source_session,
)
from incident_platform.persistence.role_execution_journal import _stored
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.role_tool_history import (
    ToolEpisodeHistory,
    replay_five_roles,
    replay_neutral_roles,
    replay_tool_episodes,
)
from incident_platform.persistence.role_tool_records import (
    SopRefreshRequest,
    SourceRefreshObserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolRefreshed,
    ToolEpisodeEvent,
    ToolEpisodeExecution,
    ToolEpisodeProfile,
    ToolObservation,
)
from incident_platform.persistence.schema import role_episode_events, role_episode_executions
from incident_platform.persistence.store import PostgresStore, _state, _version
from incident_platform.persistence.terminal_commands import _current
from incident_platform.persistence.tool_commands import SourceToolOperation, source_changes
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import IncrementRoutingCounter, StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION, apply_state_delta
from incident_platform.tools.source_material import (
    SourceMaterial,
    SourceSelection,
)


class RoleToolStore:
    profile_model: ClassVar[type[ToolEpisodeProfile] | type[FiveRoleProfile] | type[NeutralRoleProfile] | type[SingleRoleProfile]] = ToolEpisodeProfile
    execution_model: ClassVar[type[ToolEpisodeExecution] | type[FiveRoleExecution] | type[NeutralRoleExecution] | type[SingleRoleExecution]] = ToolEpisodeExecution
    event_model: ClassVar[type[ToolEpisodeEvent] | type[FiveRoleEvent] | type[NeutralRoleEvent] | type[SingleRoleEvent]] = ToolEpisodeEvent
    schema_version: ClassVar[str] = "2.0.0"

    def replay(self, execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
               events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]) -> ToolEpisodeHistory:
        return replay_tool_episodes(execution, events)

    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        owner_id: str,
        profile: ToolEpisodeProfile | FiveRoleProfile | NeutralRoleProfile | SingleRoleProfile,
        clock: Callable[[], str],
    ) -> None:
        self.sources, self.owner_id = sources, checked_id(owner_id)
        self.profile = self.profile_model.model_validate(source_document(profile))
        self._profile_bytes = exact_bytes(self.profile)
        self._state = PostgresStore(sources.engine)
        self.clock = clock

    def check(self) -> None:
        if (
            exact_bytes(self.profile_model.model_validate(source_document(self.profile)))
            != self._profile_bytes
        ):
            raise PersistenceError(
                "OWNED_EPISODE_INSTALLATION_DRIFT", "installed episode profile changed"
            )

    async def load(
        self, connection: AsyncConnection, execution_id: str, *, lock: bool
    ) -> ToolEpisodeHistory:
        result = await self.load_owned(connection, execution_id, lock=lock)
        await self._verify_receipts(connection, result)
        self.check()
        return result

    async def load_owned(
        self, connection: AsyncConnection, execution_id: str, *, lock: bool
    ) -> ToolEpisodeHistory:
        """Owned journal binding only; source/CAS admission remains a separate gate."""
        self.check()
        query = select(role_episode_executions).where(
            role_episode_executions.c.execution_id == checked_id(execution_id)
        )
        row = (
            (await connection.execute(query.with_for_update() if lock else query))
            .mappings()
            .one_or_none()
        )
        header = self._header(row)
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
        result = self._history_rows(header, rows)
        self.check()
        return result

    def _header(self, row: RowMapping | None) -> ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution:
        if row is None:
            raise PersistenceError("OWNED_EPISODE_MISSING", "actual owned execution required")
        header = _stored(row, self.execution_model)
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
        return header

    def _history_rows(self, header: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
                      rows: Sequence[RowMapping]) -> ToolEpisodeHistory:
        events = tuple(_stored(item, self.event_model) for item in rows)
        if any((event.execution_id, event.sequence) != (item["execution_id"], item["sequence"])
               for event, item in zip(events, rows, strict=True)):
            raise PersistenceError("OWNED_EPISODE_STORAGE", "event index differs from document")
        return self.replay(header, events)

    def load_on(self, connection: Connection, execution_id: str) -> ToolEpisodeHistory:
        """Actual immutable journal on the caller's transaction, not current source approval.

        Receipt/source joins are checked by async admission and the terminal command's
        current-source gate. This synchronous owner proves the original producer chain.
        """
        self.check()
        if connection.engine is not self.sources.engine.sync_engine or not connection.in_transaction():
            raise ValueError("owned role reads require the installed active transaction")
        row = connection.execute(select(role_episode_executions).where(
            role_episode_executions.c.execution_id == checked_id(execution_id))).mappings().one_or_none()
        header = self._header(row)
        rows = connection.execute(select(role_episode_events).where(
            role_episode_events.c.execution_id == execution_id).order_by(
                role_episode_events.c.sequence)).mappings().all()
        result = self._history_rows(header, rows)
        self.check()
        return result

    async def _verify_receipts(self, connection: AsyncConnection, history: ToolEpisodeHistory) -> None:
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
            elif isinstance(observed, SourceToolObserved) and observed.status == "succeeded":
                prefix = self.replay(history.execution, history.events[:index + 1])
                await self.produced(connection, prefix)
            elif isinstance(observed, SourceToolCommitted):
                prefix = self.replay(history.execution, history.events[:index])
                production = await self.produced(connection, prefix)
                original_state = _state(await _version(connection, observed.before))
                changes = source_changes(original_state, production.artifact, self.operation(prefix))
                if observed.state_receipt_id is None:
                    if changes or observed.before != observed.after:
                        raise PersistenceError("OWNED_TOOL_COMMAND", "no-op differs from original source projection")
                else:
                    receipt = await self._state._receipt(connection, observed.state_receipt_id)
                    audit_row = None if receipt is None else await association_row(connection, receipt)
                    if (receipt is None or audit_row is None or receipt.before != observed.before
                        or receipt.after != observed.after
                        or receipt.delta.actor.kind != "service" or receipt.delta.actor.actor_id != self.owner_id
                        or rfc8785.dumps([c.model_dump(mode="json") for c in receipt.delta.changes])
                        != rfc8785.dumps([c.model_dump(mode="json") for c in changes])
                        or artifact_identity(association_from_row(audit_row))[0] != artifact_identity(production.artifact)[0]):
                        raise PersistenceError("OWNED_TOOL_COMMAND", "actual source command/audit differs")
            elif isinstance(observed, SourceRefreshObserved):
                prefix = self.replay(history.execution, history.events[:index])
                await self.refreshed_production(connection, prefix, observed)
            elif isinstance(observed, SourceToolRefreshed):
                prefix = self.replay(history.execution, history.events[:index])
                for receipt_id in observed.receipt_ids:
                    refreshed = await _known(connection, receipt_id)
                    if refreshed is None or refreshed.basis != prefix.basis:
                        raise PersistenceError("OWNED_TOOL_REFRESH", "actual exact-basis production required")
            elif isinstance(observed, ResponseConsumed):
                prefix = self.replay(history.execution, history.events[:index])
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

    async def inspect(self, execution_id: str) -> ToolEpisodeHistory:
        async with read_transaction(self.sources.engine) as connection:
            return await self.load(connection, execution_id, lock=False)

    async def active(
        self, connection: AsyncConnection, basis: StateBinding, *, lock: bool = True
    ) -> IncidentState:
        # Commands retain the head lock. A read-only publication guard checks the
        # same canonical identity within its repeatable-read snapshot instead.
        state = await _current(connection, basis.run_id, basis.incident_id, lock=lock)
        if not isinstance(state, IncidentState) or bind_incident_state(state) != basis:
            raise PersistenceError(
                "OWNED_EPISODE_STALE", "original episode State is no longer current"
            )
        return state

    async def append(
        self,
        connection: AsyncConnection,
        history: ToolEpisodeHistory,
        observation: ToolObservation | FiveRoleObservation,
    ) -> ToolEpisodeHistory:
        event = self.event_model.model_validate({
            "schema_id": "owned_role_episode_event",
            "schema_version": self.schema_version,
            "execution_id": history.execution.execution_id,
            "sequence": len(history.events),
            "previous_hash": history.last_hash,
            "observation": observation,
        })
        result = self.replay(history.execution, (*history.events, event))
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
    ) -> ToolEpisodeHistory:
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
            header = self.execution_model.model_validate({
                "schema_id": "owned_role_episode_execution",
                "schema_version": self.schema_version,
                "execution_id": execution_id,
                "owner_id": self.owner_id,
                "trace_id": trace_id,
                "initial_basis": bind_incident_state(state),
                "profile": self.profile,
                "profile_hash": digest(self._profile_bytes),
            })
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
        return self.replay(header, ())

    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory:
        async with write_transaction(self.sources.engine) as connection:
            history = await self.load(connection, execution_id, lock=True)
            if history.admissions and history.consumption is None:
                return history
            ordinal = len(history.admissions)
            if ordinal >= len(self.profile.roles):
                raise PersistenceError(
                    "OWNED_EPISODE_COMPLETE", "bounded nonterminal schedule ended"
                )
            state = await self.active(connection, history.basis)
            if history.provider_calls >= self.profile.bounds.max_agent_calls:
                raise PersistenceError("OWNED_EPISODE_CALL_LIMIT", "actual call budget exhausted")
            episode_id = identity("episode", execution_id, ordinal)
            receipt_id = None
            after = history.basis
            if self.profile.roles[ordinal].role_id == "sop_context_retrieval":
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
            self.profile.source_material_policy, position=position,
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

    def proposal_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return ROLE_SET[history.admissions[-1].ordinal]

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> ToolEpisodeHistory:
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
            role = self.proposal_role(history)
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

    @staticmethod
    def operation(history: ToolEpisodeHistory) -> SourceToolOperation:
        if history.tool_observed is None or history.tool_observed.result is None:
            raise PersistenceError("OWNED_TOOL_RESULT", "actual successful source result required")
        operation = history.tool_observed.result.operation
        if operation == "sop_evaluate":
            return "sop_applicability"
        return "sop_missing" if operation == "sop_missing" else "dt_context"

    async def produced(
        self, connection: AsyncConnection, history: ToolEpisodeHistory,
    ) -> SourceObservationReceipt:
        reserved, observed, result = history.tool_reserved, history.tool_observed, history.result
        if reserved is None or observed is None or observed.result is None or result is None:
            raise PersistenceError("OWNED_TOOL_RESULT", "owned tool result is incomplete")
        produced = await _known(connection, reserved.observation_receipt_id)
        if produced is None or document_bytes(observed.result.artifact) != document_bytes(produced.artifact):
            raise PersistenceError("OWNED_TOOL_SOURCE", "actual produced source differs from tool result")
        request = result.result.tool_requests[0]
        selector = SourceToolSelection.model_validate(strict_json_loads(request.arguments_json))
        operation = source_tool_operation(request.name)
        if observed.result.resource_id != selector.resource_id or observed.result.operation != operation:
            raise PersistenceError("OWNED_TOOL_SOURCE", "source result differs from original request")
        document = strict_json_loads(produced.request_document)
        if not isinstance(document, dict):
            raise PersistenceError("OWNED_TOOL_SOURCE", "original source request unavailable")
        if isinstance(produced.artifact, SopEvaluation):
            selected = EvaluationInput.model_validate(document.get("input"))
            profile = state_source_profile({selector.resource_id: selected}, {})
            expected = tuple(s for s in self.profile.source_profile.sop if s.resource_id == selector.resource_id)
            if len(expected) != 1 or exact_bytes(profile) != exact_bytes(
                type(profile)(sop=expected, digital_twin=())
            ):
                raise PersistenceError("OWNED_TOOL_SOURCE", "original SOP selection differs from frozen profile")
        else:
            query = ContextQuery.model_validate(document.get("query"))
            profile = state_source_profile({}, {selector.resource_id: query})
            expected_dt = tuple(q for q in self.profile.source_profile.digital_twin if q.resource_id == selector.resource_id)
            if len(expected_dt) != 1 or exact_bytes(profile) != exact_bytes(
                type(profile)(sop=(), digital_twin=expected_dt)
            ):
                raise PersistenceError("OWNED_TOOL_SOURCE", "original DT selection differs from frozen profile")
        assert history.reservation is not None
        if produced.basis != history.reservation.material.selection.state:
            raise PersistenceError("OWNED_TOOL_SOURCE", "source production differs from original call basis")
        return produced

    async def commit_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        async with write_transaction(self.sources.engine) as connection:
            history = await self.load(connection, execution_id, lock=True)
            if history.result is None or history.result.result.call_id != checked_id(call_id):
                raise PersistenceError("OWNED_TOOL_CALL", "exact original tool call selector required")
            if history.tool_committed is not None:
                return history
            state = await self.active(connection, history.basis)
            produced = await self.produced(connection, history)
            assert history.reservation is not None and history.tool_reserved is not None
            ids = tuple(dict.fromkeys((*history.reservation.source_receipt_ids, produced.receipt_id)))
            await self.sources.load_verified_view_on(connection, ids, history.basis, position="current")
            changes = source_changes(state, produced.artifact, self.operation(history))
            after, receipt_id = history.basis, None
            if changes:
                receipt_id = history.tool_reserved.command_id
                delta = StateDelta.model_validate({
                    "schema_id": "state_delta", "schema_version": "1.0.0", "delta_id": receipt_id,
                    "run_id": state.run_id, "incident_id": state.incident_id,
                    "from_state_version": state.state_version, "to_state_version": state.state_version + 1,
                    "actor": {"kind": "service", "actor_id": self.owner_id, "role": None},
                    "cause": "Owned within-role source tool command.", "created_at": self.clock(),
                    "transition_rules_version": TRANSITION_RULES_VERSION,
                    "references": {"evidence_refs": [], "sop_refs": [], "digital_twin_refs": []},
                    "changes": changes,
                })

                async def transition(conn: AsyncConnection, current: IncidentState) -> tuple[IncidentState, AuditArtifact]:
                    await self.sources.load_verified_view_on(conn, ids, history.basis, position="current")
                    if source_changes(current, produced.artifact, self.operation(history)) != changes:
                        raise PersistenceError("OWNED_TOOL_SOURCE", "source-derived State changes drifted")
                    return apply_state_delta(current, delta), produced.artifact

                receipt = await self._state._commit_on(connection, history.basis, delta, receipt_id,
                                                       transition, lambda row: row is None)
                after = receipt.after
            result = await self.append(connection, history, SourceToolCommitted(
                kind="source_tool_committed", call_id=history.tool_reserved.call_id,
                before=history.basis, after=after, state_receipt_id=receipt_id,
            ))
            await self.sources.load_verified_view_on(connection, ids, history.basis, position="historical")
            self.check()
            return result

    async def refreshed_production(
        self, connection: AsyncConnection, history: ToolEpisodeHistory, observed: SourceRefreshObserved,
    ) -> SourceObservationReceipt:
        reserved = history.refresh_reservation
        if reserved is None or reserved.receipt_id != observed.receipt_id:
            raise PersistenceError("OWNED_TOOL_REFRESH", "actual reserved refresh required")
        production = await _known(connection, observed.receipt_id)
        if (production is None or production.basis != history.basis
            or document_bytes(production.artifact) != document_bytes(observed.observation.artifact)):
            raise PersistenceError("OWNED_TOOL_REFRESH", "refresh differs from actual current production")
        document = strict_json_loads(production.request_document)
        if not isinstance(document, dict):
            raise PersistenceError("OWNED_TOOL_REFRESH", "original production request unavailable")
        if isinstance(reserved.request, SopRefreshRequest):
            expected = reserved.request.input.model_dump(mode="json")
            if document.get("evaluation_id") != reserved.request.evaluation_id or rfc8785.dumps(document.get("input")) != rfc8785.dumps(expected):
                raise PersistenceError("OWNED_TOOL_REFRESH", "actual SOP refresh request differs")
        elif rfc8785.dumps(document.get("query")) != rfc8785.dumps(reserved.request.query.model_dump(mode="json")):
            raise PersistenceError("OWNED_TOOL_REFRESH", "actual DT refresh request differs")
        return production


class FiveRoleStore(RoleToolStore):
    """Exact new codec over the same owned transaction/receipt machinery."""

    profile_model = FiveRoleProfile
    execution_model = FiveRoleExecution
    event_model = FiveRoleEvent
    schema_version = "3.0.0"

    def replay(self, execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
               events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]) -> ToolEpisodeHistory:
        return replay_five_roles(execution, events)


class NeutralRoleStore(RoleToolStore):
    """Exact neutral-verifier codec; older store factories still reject this family."""

    profile_model = NeutralRoleProfile
    execution_model = NeutralRoleExecution
    event_model = NeutralRoleEvent
    schema_version = "4.0.0"

    def replay(self, execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
               events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]) -> ToolEpisodeHistory:
        return replay_neutral_roles(execution, events)
