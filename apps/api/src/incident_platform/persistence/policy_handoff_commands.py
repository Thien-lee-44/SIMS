"""Owned policy-stop reservation/CAS/outbox, without provider or semantic acceptance."""

import asyncio
from collections.abc import Callable

from pydantic import TypeAdapter
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.policy_handoff import (
    PolicyHandoffProfile,
    StopExecutionReference,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.policy_handoff_owner import AdaptivePolicyStopOwner
from incident_platform.persistence.policy_handoff_records import (
    PolicyHandoffOutbox,
    PolicyHandoffOutcome,
    PolicyHandoffPreparation,
    PolicyHandoffRequest,
)
from incident_platform.persistence.records import checked_bytes, storage_digest
from incident_platform.persistence.role_episode_store import identity
from incident_platform.persistence.schema import (
    commit_receipts,
    incident_heads,
    state_deltas,
    state_versions,
    terminal_commands,
    terminal_outbox,
    terminal_outcomes,
    terminal_preparations,
)
from incident_platform.persistence.store import _scope, _state
from incident_platform.persistence.terminal_commands import _document
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.policy_terminal import (
    PolicyFinalize,
    PolicyTerminalDelta,
    apply_policy_terminal_delta,
    bind_policy_terminal,
    load_policy_terminal_delta,
    load_policy_terminal_state,
    policy_bytes,
    policy_hash,
)


def source_request(
    profile: PolicyHandoffProfile,
    selected: StopExecutionReference,
) -> PolicyHandoffRequest:
    """Derive the exact policy command from its frozen profile and stop tail."""
    reference = StopExecutionReference.model_validate(source_snapshot(selected))
    return PolicyHandoffRequest(
        schema_id="policy_handoff_command",
        schema_version="1.0.0",
        command_id=identity("policy-handoff", reference.execution_id, 0),
        execution=reference,
        profile=PolicyHandoffProfile.model_validate(source_snapshot(profile)),
    )


class PolicyHandoffStore:
    def __init__(self, owner: AdaptivePolicyStopOwner, *, clock: Callable[[], str]) -> None:
        self._owner, self._engine, self._clock = owner, owner.engine, clock

    def _request(self, selected: StopExecutionReference) -> PolicyHandoffRequest:
        self._owner.check()
        reference = StopExecutionReference.model_validate(source_snapshot(selected))
        if reference.owner_id != self._owner.adaptive.owner_id:
            raise PersistenceError("POLICY_HANDOFF_OWNER", "selector belongs to another owner")
        return source_request(self._owner.profile, reference)

    async def submit(self, selected: StopExecutionReference) -> PolicyHandoffOutcome:
        request = self._request(selected)
        async with write_transaction(self._engine) as connection:
            known = await self._existing(connection, request)
            if known is not None:
                return known
            # Serialize on the actual owned execution before checking current active State.
            # A concurrent winner may already have finalized it; return that original outcome.
            await self._owner.adaptive._load(connection, request.execution.execution_id, lock=True)
            known = await self._existing(connection, request)
            if known is not None:
                return known
            owned = await self._owner.prepare_on(connection, request.execution)
            created = TypeAdapter(UtcTimestamp).validate_python(self._clock())
            basis = owned.observation.basis
            assert basis.kind == "state"
            delta = PolicyTerminalDelta.model_validate(
                {
                    "schema_id": "state_delta",
                    "schema_version": "3.0.0",
                    "delta_id": request.command_id,
                    "run_id": basis.state.run_id,
                    "incident_id": basis.state.incident_id,
                    "from_state_version": basis.state.state_version,
                    "to_state_version": basis.state.state_version + 1,
                    "before": basis.state,
                    "actor": {
                        "kind": "service",
                        "actor_id": request.execution.owner_id,
                        "role": None,
                    },
                    "cause": "System policy handoff: " + owned.observation.trigger,
                    "created_at": created,
                    "transition_rules_version": "system-policy-terminal-r1",
                    "change": {
                        "operation": "finalize_policy_handoff",
                        "observation": owned.observation,
                    },
                }
            )
            prepared = PolicyHandoffPreparation(
                schema_id="policy_handoff_preparation",
                schema_version="1.0.0",
                command_id=request.command_id,
                request_hash=policy_hash(request),
                created_at=created,
                delta=delta,
            )
            raw = policy_bytes(request)
            await connection.execute(
                insert(terminal_commands).values(
                    command_id=request.command_id,
                    run_id=basis.state.run_id,
                    incident_id=basis.state.incident_id,
                    state_version=basis.state.state_version,
                    created_at=created,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            raw = policy_bytes(prepared)
            await connection.execute(
                insert(terminal_preparations).values(
                    command_id=request.command_id, document=raw, storage_sha256=storage_digest(raw)
                )
            )
            owned.current_guard()
        # A pending reservation never automatically re-enters this path on retry.
        try:
            return await self._finish(request, prepared)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if "COMMIT_OUTCOME_UNKNOWN" not in getattr(exc, "__notes__", ()):
                await self._retain_failure(request, "cancelled", "POLICY_HANDOFF_CANCELLED", exc)
            raise
        except PersistenceError as exc:
            await self._retain_failure(request, "failed", exc.code, exc)
            raise

    async def _existing(
        self, connection: AsyncConnection, request: PolicyHandoffRequest
    ) -> PolicyHandoffOutcome | None:
        row = (
            (
                await connection.execute(
                    select(terminal_commands).where(
                        terminal_commands.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        original = _document(row, PolicyHandoffRequest)
        if policy_bytes(original) != policy_bytes(request):
            raise PersistenceError(
                "POLICY_HANDOFF_CONFLICT", "original policy command intent differs"
            )
        result = await self._outcome(connection, request)
        if result is None:
            raise CommitOutcomeUnknown()
        return result

    async def _finish(
        self, request: PolicyHandoffRequest, prepared: PolicyHandoffPreparation
    ) -> PolicyHandoffOutcome:
        async with write_transaction(self._engine) as connection:
            owned = await self._owner.prepare_on(connection, request.execution)
            original = (
                (
                    await connection.execute(
                        select(terminal_preparations).where(
                            terminal_preparations.c.command_id == request.command_id
                        )
                    )
                )
                .mappings()
                .one()
            )
            if (
                policy_bytes(_document(original, PolicyHandoffPreparation))
                != policy_bytes(prepared)
                or prepared.request_hash != policy_hash(request)
                or not isinstance(prepared.delta.change, PolicyFinalize)
                or policy_bytes(prepared.delta.change.observation)
                != policy_bytes(owned.observation)
            ):
                raise PersistenceError("POLICY_HANDOFF_DRIFT", "original owned preparation changed")
            state = apply_policy_terminal_delta(owned.state, prepared.delta)
            raw = policy_bytes(prepared.delta)
            await connection.execute(
                insert(state_deltas).values(
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    delta_id=request.command_id,
                    from_state_version=prepared.delta.from_state_version,
                    to_state_version=state.state_version,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            raw = policy_bytes(state)
            await connection.execute(
                insert(state_versions).values(
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    state_version=state.state_version,
                    producing_delta_id=request.command_id,
                    state_hash=policy_hash(state).value,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            changed = await connection.execute(
                update(incident_heads)
                .where(
                    _scope(incident_heads, state.run_id, state.incident_id),
                    incident_heads.c.state_version == prepared.delta.from_state_version,
                )
                .values(state_version=state.state_version)
            )
            if changed.rowcount != 1:
                raise PersistenceError(
                    "POLICY_HANDOFF_STALE", "original policy terminal head CAS failed"
                )
            await connection.execute(
                insert(commit_receipts).values(
                    receipt_id=request.command_id,
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    to_state_version=state.state_version,
                    delta_id=request.command_id,
                )
            )
            result = PolicyHandoffOutcome(
                schema_id="policy_handoff_outcome",
                schema_version="1.0.0",
                command_id=request.command_id,
                request_hash=policy_hash(request),
                disposition="committed",
                state=state,
                failure_code=None,
            )
            await self._append_outcome(connection, result)
            event = PolicyHandoffOutbox(
                schema_id="policy_handoff_outbox",
                schema_version="1.0.0",
                event_id=request.command_id,
                command_id=request.command_id,
                state=bind_policy_terminal(state),
                observation_id=state.observation.observation_id,
                delivery_status="pending",
            )
            raw = policy_bytes(event)
            await connection.execute(
                insert(terminal_outbox).values(
                    event_id=request.command_id,
                    command_id=request.command_id,
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            owned.current_guard()
        return result

    async def recover(self, selected: StopExecutionReference) -> PolicyHandoffOutcome | None:
        """Historical acknowledgement only, including after head advance; never reroute."""
        request = self._request(selected)
        async with read_transaction(self._engine) as connection:
            existing = await self._existing(connection, request)
            return existing

    async def _outcome(
        self, connection: AsyncConnection, request: PolicyHandoffRequest
    ) -> PolicyHandoffOutcome | None:
        row = (
            (
                await connection.execute(
                    select(terminal_outcomes).where(
                        terminal_outcomes.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        result = _document(row, PolicyHandoffOutcome)
        command = (
            (
                await connection.execute(
                    select(terminal_commands).where(
                        terminal_commands.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one()
        )
        if (
            policy_bytes(_document(command, PolicyHandoffRequest)) != policy_bytes(request)
            or result.command_id != request.command_id
            or result.request_hash != policy_hash(request)
            or result.disposition != row["disposition"]
        ):
            raise PersistenceError(
                "POLICY_HANDOFF_STORAGE", "retained outcome differs from owned command"
            )
        if result.state is not None:
            state = result.state
            version = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            _scope(state_versions, state.run_id, state.incident_id),
                            state_versions.c.state_version == state.state_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            stored_bytes = checked_bytes(version["document"], version["storage_sha256"])
            if (
                policy_bytes(load_policy_terminal_state(stored_bytes)) != policy_bytes(state)
                or version["state_hash"] != policy_hash(state).value
                or version["producing_delta_id"] != request.command_id
                or row["receipt_id"] != request.command_id
            ):
                raise PersistenceError("POLICY_HANDOFF_STORAGE", "canonical terminal State differs")
            receipt = (
                (
                    await connection.execute(
                        select(commit_receipts).where(
                            commit_receipts.c.receipt_id == request.command_id
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if receipt is None or (
                receipt["run_id"],
                receipt["incident_id"],
                receipt["to_state_version"],
                receipt["delta_id"],
            ) != (state.run_id, state.incident_id, state.state_version, request.command_id):
                raise PersistenceError(
                    "POLICY_HANDOFF_STORAGE", "actual canonical commit receipt required"
                )
            if (command["run_id"], command["incident_id"], command["state_version"]) != (
                state.run_id,
                state.incident_id,
                state.active_basis.state_version,
            ):
                raise PersistenceError(
                    "POLICY_HANDOFF_STORAGE", "command index differs from original basis"
                )
            await self._check_history(connection, request, result, command["created_at"])
        elif row["receipt_id"] is not None:
            raise PersistenceError("POLICY_HANDOFF_STORAGE", "failed command has a commit receipt")
        return result

    async def _check_history(
        self,
        connection: AsyncConnection,
        request: PolicyHandoffRequest,
        result: PolicyHandoffOutcome,
        created: str,
    ) -> None:
        state = result.state
        assert state is not None
        prep_row = (
            (
                await connection.execute(
                    select(terminal_preparations).where(
                        terminal_preparations.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one()
        )
        prepared = _document(prep_row, PolicyHandoffPreparation)
        delta_row = (
            (
                await connection.execute(
                    select(state_deltas).where(
                        _scope(state_deltas, state.run_id, state.incident_id),
                        state_deltas.c.delta_id == request.command_id,
                    )
                )
            )
            .mappings()
            .one()
        )
        delta = load_policy_terminal_delta(
            checked_bytes(delta_row["document"], delta_row["storage_sha256"])
        )
        active_row = (
            (
                await connection.execute(
                    select(state_versions).where(
                        _scope(state_versions, state.run_id, state.incident_id),
                        state_versions.c.state_version == state.active_basis.state_version,
                    )
                )
            )
            .mappings()
            .one()
        )
        active = _state(active_row)
        event_row = (
            (
                await connection.execute(
                    select(terminal_outbox).where(
                        terminal_outbox.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one()
        )
        event = _document(event_row, PolicyHandoffOutbox)
        await self._owner.verify_history_on(
            connection, request.execution, active, state.observation
        )
        if (
            prepared.command_id != request.command_id
            or prepared.request_hash != policy_hash(request)
            or prepared.created_at != created
            or delta.created_at != created
            or delta.delta_id != request.command_id
            or delta.actor.kind != "service"
            or delta.actor.actor_id != request.execution.owner_id
            or delta.cause != "System policy handoff: " + state.observation.trigger
            or policy_bytes(prepared.delta) != policy_bytes(delta)
            or policy_bytes(apply_policy_terminal_delta(active, delta)) != policy_bytes(state)
            or policy_bytes(state.observation.execution) != policy_bytes(request.execution)
            or policy_bytes(state.observation.profile) != policy_bytes(request.profile)
            or event.command_id != request.command_id
            or event.event_id != request.command_id
            or event.state != bind_policy_terminal(state)
            or event.observation_id != state.observation.observation_id
            or (
                event_row["run_id"],
                event_row["incident_id"],
                event_row["state_version"],
                event_row["event_id"],
            )
            != (state.run_id, state.incident_id, state.state_version, request.command_id)
            or (delta_row["from_state_version"], delta_row["to_state_version"])
            != (state.active_basis.state_version, state.state_version)
        ):
            raise PersistenceError("POLICY_HANDOFF_STORAGE", "original policy command joins differ")

    async def _append_outcome(
        self, connection: AsyncConnection, result: PolicyHandoffOutcome
    ) -> None:
        raw = policy_bytes(result)
        await connection.execute(
            insert(terminal_outcomes).values(
                command_id=result.command_id,
                disposition=result.disposition,
                receipt_id=result.command_id if result.state else None,
                document=raw,
                storage_sha256=storage_digest(raw),
            )
        )

    async def _retain_failure(
        self, request: PolicyHandoffRequest, disposition: str, code: str, original: BaseException
    ) -> None:
        try:
            async with write_transaction(self._engine) as connection:
                # Serialize against the owned command; never touch a model predecessor.
                await connection.execute(
                    select(terminal_commands)
                    .where(terminal_commands.c.command_id == request.command_id)
                    .with_for_update()
                )
                if await self._outcome(connection, request) is None:
                    result = PolicyHandoffOutcome.model_validate(
                        {
                            "schema_id": "policy_handoff_outcome",
                            "schema_version": "1.0.0",
                            "command_id": request.command_id,
                            "request_hash": policy_hash(request),
                            "disposition": disposition,
                            "state": None,
                            "failure_code": code,
                        }
                    )
                    await self._append_outcome(connection, result)
        except (PersistenceError, ValueError, TypeError, asyncio.CancelledError):
            original.add_note("POLICY_HANDOFF_FAILURE_RETENTION_UNCERTAIN")
