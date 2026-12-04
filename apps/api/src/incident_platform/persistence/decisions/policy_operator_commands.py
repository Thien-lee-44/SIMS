"""Save the operator's decision after checking their permission."""

import asyncio
import inspect
from collections.abc import Callable

from pydantic import TypeAdapter
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql.base import Executable

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.persistence.decisions.final_decision_commands import _digest, _document
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    OperatorAuthorization,
)
from incident_platform.persistence.decisions.policy_handoff_commands import PolicyHandoffStore
from incident_platform.persistence.decisions.policy_operator_records import (
    OPERATOR_ACTION_CANCELLED,
    OPERATOR_ACTION_FAILED,
    POLICY_OPERATOR_OUTBOX_KIND,
    POLICY_OPERATOR_OUTCOME_KIND,
    POLICY_OPERATOR_PREPARATION_KIND,
    PolicyOperatorAuthorizationPort,
    PolicyOperatorOutbox,
    PolicyOperatorOutcome,
    PolicyOperatorPreparation,
    PolicyOperatorRequest,
)
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.persistence.records import checked_bytes
from incident_platform.persistence.schema import (
    commit_receipts,
    decision_commands,
    decision_outbox,
    decision_outcomes,
    decision_preparations,
    incident_heads,
    state_deltas,
    state_versions,
)
from incident_platform.persistence.state_rows import incident_scope
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.final_state import ProposedOutputReference
from incident_platform.state.policy_handoff_state import (
    POLICY_HANDOFF_CHANGE_KIND,
    POLICY_OPERATOR_AUDIT_KIND,
    PolicyHandoffBinding,
    PolicyHandoffChange,
    PolicyHandoffState,
    PolicyOperatorAudit,
    apply_policy_handoff_change,
    bind_policy_handoff_state,
    load_policy_handoff_change,
    load_policy_handoff_state,
    policy_bytes,
    policy_hash,
)


async def _one(connection: AsyncConnection, statement: Executable) -> RowMapping:
    row = (await connection.execute(statement)).mappings().one_or_none()
    if row is None:
        raise PersistenceError("POLICY_OPERATOR_STORAGE", "The original command record is missing.")
    return row


def _delta(
    state: PolicyHandoffState,
    request: PolicyOperatorRequest,
    authorization: OperatorAuthorization,
    created: str,
) -> PolicyHandoffChange:
    if authorization.request_hash != policy_hash(request):
        raise PersistenceError("POLICY_OPERATOR_AUTHORIZATION", "grant differs from exact request")
    proposed = request.proposed_revision
    if proposed is not None and (
        proposed.basis.kind != "state" or proposed.basis.state != state.active_basis
    ):
        raise PersistenceError(
            "POLICY_OPERATOR_REVISION", "The change must use the original incident state."
        )
    reference = (
        None
        if proposed is None
        else ProposedOutputReference(
            schema_id=proposed.schema_id,
            artifact_hash=_digest(write_stable_json(proposed.model_dump(mode="json"))),
        )
    )
    audit = PolicyOperatorAudit(
        schema_id=POLICY_OPERATOR_AUDIT_KIND,
        audit_id=request.command_id,
        before=request.before,
        handoff_observation_id=state.observation.observation_id,
        actor_id=authorization.actor_id,
        authorization_id=authorization.authorization_id,
        authorization_source=authorization.source_id,
        authorization_policy_version=authorization.policy_version,
        decision=request.decision,
        reason=request.reason,
        created_at=created,
        proposed_revision=reference,
    )
    return PolicyHandoffChange.model_validate(
        {
            "schema_id": POLICY_HANDOFF_CHANGE_KIND,
            "delta_id": request.command_id,
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "from_state_version": state.state_version,
            "to_state_version": state.state_version + 1,
            "before": request.before,
            "actor": {"kind": "operator", "actor_id": authorization.actor_id, "role": None},
            "cause": request.reason,
            "created_at": created,
            "change_rule": "apply_handoff_policy",
            "change": {"operation": "record_policy_operator_decision", "audit": audit},
        }
    )


class PolicyOperatorStore:
    def __init__(
        self,
        policy: PolicyHandoffStore,
        *,
        operators: PolicyOperatorAuthorizationPort,
        clock: Callable[[], str],
    ) -> None:
        self._policy, self._operators, self._clock = policy, operators, clock
        self._engine = policy._engine
        self._installed = (policy, operators, clock, self._engine)

    def _check(self) -> None:
        if any(
            a is not b
            for a, b in zip(
                self._installed,
                (self._policy, self._operators, self._clock, self._engine),
                strict=True,
            )
        ):
            raise PersistenceError(
                "POLICY_OPERATOR_INSTALLATION", "The installed command services changed."
            )
        self._policy._policy_check.check()

    def _verify(
        self,
        connection: Connection,
        request: PolicyOperatorRequest,
        authorization: OperatorAuthorization,
    ) -> None:
        self._check()
        if connection.engine is not self._engine.sync_engine or not connection.in_transaction():
            raise PersistenceError(
                "POLICY_OPERATOR_AUTHORIZATION", "actual commit transaction required"
            )
        selected = PolicyOperatorRequest.model_validate(copy_source_values(request))
        grant = OperatorAuthorization.model_validate(copy_source_values(authorization))
        if grant.request_hash != policy_hash(selected):
            raise PersistenceError(
                "POLICY_OPERATOR_AUTHORIZATION", "grant differs from exact request"
            )
        result = self._operators.verify_on(connection, grant, selected)
        if inspect.iscoroutine(result):
            result.close()
        if (
            result is not None
            or policy_bytes(selected) != policy_bytes(request)
            or policy_bytes(grant) != policy_bytes(authorization)
        ):
            raise PersistenceError(
                "POLICY_OPERATOR_AUTHORIZATION",
                "The permission service changed the requested scope or returned only a flag.",
            )
        self._check()

    async def _state_at(
        self, connection: AsyncConnection, binding: PolicyHandoffBinding
    ) -> PolicyHandoffState:
        row = await _one(
            connection,
            select(state_versions).where(
                incident_scope(state_versions, binding.run_id, binding.incident_id),
                state_versions.c.state_version == binding.state_version,
            ),
        )
        state = load_policy_handoff_state(checked_bytes(row["document"], row["storage_sha256"]))
        if bind_policy_handoff_state(state) != binding or row["state_hash"] != binding.state_hash.value:
            raise PersistenceError("POLICY_OPERATOR_STORAGE", "original State binding differs")
        return state

    async def _current(
        self, connection: AsyncConnection, request: PolicyOperatorRequest
    ) -> PolicyHandoffState:
        head = await _one(
            connection,
            select(incident_heads)
            .where(incident_scope(incident_heads, request.before.run_id, request.before.incident_id))
            .with_for_update(),
        )
        if head["state_version"] != request.before.state_version:
            raise PersistenceError("POLICY_OPERATOR_STALE", "exact final head changed")
        state = await self._state_at(connection, request.before)
        await self._history(connection, state)
        return state

    async def _history(self, connection: AsyncConnection, state: PolicyHandoffState) -> None:
        root_request = self._policy._request(state.observation.execution)
        root = await self._policy._existing(connection, root_request)
        if root is None or root.state is None:
            raise PersistenceError("POLICY_OPERATOR_STORAGE", "The original policy stop record is required.")
        current = root.state
        for reference in state.operator_audits:
            row = await _one(
                connection,
                select(decision_commands).where(
                    decision_commands.c.command_id == reference.audit_id
                ),
            )
            request = _document(row, PolicyOperatorRequest)
            current = await self._step(connection, request, current)
            if current.operator_audits[-1] != reference:
                raise PersistenceError(
                    "POLICY_OPERATOR_STORAGE", "audit differs from issued command"
                )
        if policy_bytes(current) != policy_bytes(state):
            raise PersistenceError("POLICY_OPERATOR_STORAGE", "original operator history differs")

    async def _step(
        self,
        connection: AsyncConnection,
        request: PolicyOperatorRequest,
        before: PolicyHandoffState,
    ) -> PolicyHandoffState:
        command = await _one(
            connection,
            select(decision_commands).where(decision_commands.c.command_id == request.command_id),
        )
        prep = _document(
            await _one(
                connection,
                select(decision_preparations).where(
                    decision_preparations.c.command_id == request.command_id
                ),
            ),
            PolicyOperatorPreparation,
        )
        if (
            policy_bytes(_document(command, PolicyOperatorRequest)) != policy_bytes(request)
            or (command["run_id"], command["incident_id"], command["state_version"])
            != (before.run_id, before.incident_id, before.state_version)
            or request.before != bind_policy_handoff_state(before)
            or prep.command_id != request.command_id
            or prep.request_hash != policy_hash(request)
        ):
            raise PersistenceError(
                "POLICY_OPERATOR_STORAGE", "original command/preparation binding differs"
            )
        expected = _delta(before, request, prep.authorization, command["created_at"])
        if policy_bytes(expected) != policy_bytes(prep.delta):
            raise PersistenceError(
                "POLICY_OPERATOR_STORAGE", "audit differs from saved issued authorization"
            )
        after = apply_policy_handoff_change(before, expected)
        delta_row = await _one(
            connection,
            select(state_deltas).where(
                incident_scope(state_deltas, after.run_id, after.incident_id),
                state_deltas.c.delta_id == request.command_id,
            ),
        )
        actual_delta = load_policy_handoff_change(
            checked_bytes(delta_row["document"], delta_row["storage_sha256"])
        )
        version = await _one(
            connection,
            select(state_versions).where(
                incident_scope(state_versions, after.run_id, after.incident_id),
                state_versions.c.state_version == after.state_version,
            ),
        )
        receipt = await _one(
            connection,
            select(commit_receipts).where(commit_receipts.c.receipt_id == request.command_id),
        )
        outcome_row = await _one(
            connection,
            select(decision_outcomes).where(decision_outcomes.c.command_id == request.command_id),
        )
        outcome = _document(outcome_row, PolicyOperatorOutcome)
        event_row = await _one(
            connection,
            select(decision_outbox).where(decision_outbox.c.command_id == request.command_id),
        )
        event = _document(event_row, PolicyOperatorOutbox)
        assert expected.change.operation == "record_policy_operator_decision"
        if (
            policy_bytes(actual_delta) != policy_bytes(expected)
            or (delta_row["from_state_version"], delta_row["to_state_version"])
            != (before.state_version, after.state_version)
            or version["producing_delta_id"] != request.command_id
            or policy_bytes(await self._state_at(connection, bind_policy_handoff_state(after)))
            != policy_bytes(after)
            or (
                receipt["run_id"],
                receipt["incident_id"],
                receipt["to_state_version"],
                receipt["delta_id"],
            )
            != (after.run_id, after.incident_id, after.state_version, request.command_id)
            or outcome.command_id != request.command_id
            or outcome.request_hash != policy_hash(request)
            or outcome.state is None
            or policy_bytes(outcome.state) != policy_bytes(after)
            or outcome_row["receipt_id"] != request.command_id
            or outcome_row["disposition"] != DECISION_COMMITTED
            or event.command_id != request.command_id
            or event.event_id != request.command_id
            or event.state != bind_policy_handoff_state(after)
            or policy_bytes(event.operator_audit) != policy_bytes(expected.change.audit)
            or (
                event_row["run_id"],
                event_row["incident_id"],
                event_row["state_version"],
                event_row["event_id"],
            )
            != (after.run_id, after.incident_id, after.state_version, request.command_id)
        ):
            raise PersistenceError(
                "POLICY_OPERATOR_STORAGE", "original atomic operator joins differ"
            )
        return after

    async def _known(
        self, connection: AsyncConnection, request: PolicyOperatorRequest
    ) -> PolicyOperatorOutcome | None:
        row = (
            (
                await connection.execute(
                    select(decision_commands).where(
                        decision_commands.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        if policy_bytes(_document(row, PolicyOperatorRequest)) != policy_bytes(request):
            raise PersistenceError(
                "POLICY_OPERATOR_CONFLICT", "command identity already has another intent"
            )
        outcome_row = (
            (
                await connection.execute(
                    select(decision_outcomes).where(
                        decision_outcomes.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if outcome_row is None:
            raise CommitOutcomeUnknown()
        outcome = _document(outcome_row, PolicyOperatorOutcome)
        if (
            outcome.command_id != request.command_id
            or outcome.request_hash != policy_hash(request)
            or outcome.disposition != outcome_row["disposition"]
        ):
            raise PersistenceError("POLICY_OPERATOR_STORAGE", "original outcome binding differs")
        if outcome.state is not None:
            if (
                outcome_row["receipt_id"] != request.command_id
                or not outcome.state.operator_audits
                or outcome.state.operator_audits[-1].audit_id != request.command_id
                or outcome.state.state_version != request.before.state_version + 1
            ):
                raise PersistenceError(
                    "POLICY_OPERATOR_STORAGE", "outcome lacks its original audit commit"
                )
            await self._history(connection, outcome.state)
        else:
            committed = (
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
            if outcome_row["receipt_id"] is not None or committed is not None:
                raise PersistenceError(
                    "POLICY_OPERATOR_STORAGE", "A failed command cannot have a confirmed state change."
                )
        return outcome

    async def recover(self, value: PolicyOperatorRequest) -> PolicyOperatorOutcome | None:
        self._check()
        request = PolicyOperatorRequest.model_validate(copy_source_values(value))
        async with read_transaction(self._engine) as connection:
            return await self._known(connection, request)

    async def submit(self, value: PolicyOperatorRequest) -> PolicyOperatorOutcome:
        self._check()
        request = PolicyOperatorRequest.model_validate(copy_source_values(value))
        async with write_transaction(self._engine) as connection:
            known = await self._known(connection, request)
            if known is not None:
                return known
            # Existing final commands lock State head then the authorization for the same command.
            await _one(
                connection,
                select(incident_heads)
                .where(incident_scope(incident_heads, request.before.run_id, request.before.incident_id))
                .with_for_update(),
            )
            known = await self._known(connection, request)
            if known is not None:
                return known
            state = await self._current(connection, request)
            self._check()
            selected = PolicyOperatorRequest.model_validate(copy_source_values(request))
            issued = self._operators.authorize(selected)
            if inspect.iscoroutine(issued):
                issued.close()
                raise PersistenceError(
                    "POLICY_OPERATOR_AUTHORIZATION", "synchronous authorization required"
                )
            grant = OperatorAuthorization.model_validate(copy_source_values(issued))
            if policy_bytes(selected) != policy_bytes(request):
                raise PersistenceError(
                    "POLICY_OPERATOR_AUTHORIZATION", "The service changed the requested action."
                )
            created = TypeAdapter(UtcTimestamp).validate_python(self._clock())
            delta = _delta(state, request, grant, created)
            prep = PolicyOperatorPreparation(
                schema_id=POLICY_OPERATOR_PREPARATION_KIND,
                command_id=request.command_id,
                request_hash=policy_hash(request),
                authorization=grant,
                delta=delta,
            )
            raw = policy_bytes(request)
            await connection.execute(
                insert(decision_commands).values(
                    command_id=request.command_id,
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    state_version=state.state_version,
                    created_at=created,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            raw = policy_bytes(prep)
            await connection.execute(
                insert(decision_preparations).values(
                    command_id=request.command_id, document=raw, storage_sha256=hash_bytes(raw)
                )
            )
            await connection.run_sync(self._verify, request, grant)
        try:
            return await self._finish(request, prep)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if COMMIT_OUTCOME_UNKNOWN not in getattr(exc, "__notes__", ()):
                await self._failure(request, OPERATOR_ACTION_CANCELLED, "POLICY_OPERATOR_CANCELLED", exc)
            raise
        except PersistenceError as exc:
            await self._failure(request, OPERATOR_ACTION_FAILED, exc.code, exc)
            raise

    async def _finish(
        self, request: PolicyOperatorRequest, prep: PolicyOperatorPreparation
    ) -> PolicyOperatorOutcome:
        async with write_transaction(self._engine) as connection:
            state = await self._current(connection, request)
            original = _document(
                await _one(
                    connection,
                    select(decision_preparations).where(
                        decision_preparations.c.command_id == request.command_id
                    ),
                ),
                PolicyOperatorPreparation,
            )
            command = await _one(
                connection,
                select(decision_commands).where(
                    decision_commands.c.command_id == request.command_id
                ),
            )
            if (
                policy_bytes(original) != policy_bytes(prep)
                or policy_bytes(_document(command, PolicyOperatorRequest)) != policy_bytes(request)
                or prep.request_hash != policy_hash(request)
                or prep.command_id != request.command_id
                or policy_bytes(_delta(state, request, prep.authorization, command["created_at"]))
                != policy_bytes(prep.delta)
            ):
                raise PersistenceError("POLICY_OPERATOR_STORAGE", "original preparation changed")
            after = apply_policy_handoff_change(state, prep.delta)
            await connection.run_sync(self._verify, request, prep.authorization)
            await self._publish(connection, request, prep.delta, after)
            result = PolicyOperatorOutcome(
                schema_id=POLICY_OPERATOR_OUTCOME_KIND,
                command_id=request.command_id,
                request_hash=policy_hash(request),
                disposition=DECISION_COMMITTED,
                state=after,
                failure_code=None,
            )
            await self._append_outcome(connection, result)
            assert prep.delta.change.operation == "record_policy_operator_decision"
            event = PolicyOperatorOutbox(
                schema_id=POLICY_OPERATOR_OUTBOX_KIND,
                event_id=request.command_id,
                command_id=request.command_id,
                state=bind_policy_handoff_state(after),
                operator_audit=prep.delta.change.audit,
                delivery_status="waiting_for_delivery",
            )
            raw = policy_bytes(event)
            await connection.execute(
                insert(decision_outbox).values(
                    event_id=request.command_id,
                    command_id=request.command_id,
                    run_id=after.run_id,
                    incident_id=after.incident_id,
                    state_version=after.state_version,
                    document=raw,
                    storage_sha256=hash_bytes(raw),
                )
            )
            await connection.run_sync(self._verify, request, prep.authorization)
        return result

    async def _publish(
        self,
        connection: AsyncConnection,
        request: PolicyOperatorRequest,
        delta: PolicyHandoffChange,
        state: PolicyHandoffState,
    ) -> None:
        raw = policy_bytes(delta)
        await connection.execute(
            insert(state_deltas).values(
                run_id=state.run_id,
                incident_id=state.incident_id,
                delta_id=request.command_id,
                from_state_version=delta.from_state_version,
                to_state_version=state.state_version,
                document=raw,
                storage_sha256=hash_bytes(raw),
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
                storage_sha256=hash_bytes(raw),
            )
        )
        changed = await connection.execute(
            update(incident_heads)
            .where(
                incident_scope(incident_heads, state.run_id, state.incident_id),
                incident_heads.c.state_version == delta.from_state_version,
            )
            .values(state_version=state.state_version)
        )
        if changed.rowcount != 1:
            raise PersistenceError("POLICY_OPERATOR_STALE", "original State head CAS failed")
        await connection.execute(
            insert(commit_receipts).values(
                receipt_id=request.command_id,
                run_id=state.run_id,
                incident_id=state.incident_id,
                to_state_version=state.state_version,
                delta_id=request.command_id,
            )
        )

    async def _append_outcome(
        self, connection: AsyncConnection, outcome: PolicyOperatorOutcome
    ) -> None:
        raw = policy_bytes(outcome)
        await connection.execute(
            insert(decision_outcomes).values(
                command_id=outcome.command_id,
                disposition=outcome.disposition,
                receipt_id=outcome.command_id if outcome.state is not None else None,
                document=raw,
                storage_sha256=hash_bytes(raw),
            )
        )

    async def _failure(
        self, request: PolicyOperatorRequest, disposition: str, code: str, original: BaseException
    ) -> None:
        try:
            async with write_transaction(self._engine) as connection:
                await _one(
                    connection,
                    select(decision_commands)
                    .where(decision_commands.c.command_id == request.command_id)
                    .with_for_update(),
                )
                row = (
                    (
                        await connection.execute(
                            select(decision_outcomes).where(
                                decision_outcomes.c.command_id == request.command_id
                            )
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                if row is None:
                    outcome = PolicyOperatorOutcome.model_validate(
                        {
                            "schema_id": POLICY_OPERATOR_OUTCOME_KIND,
                            "command_id": request.command_id,
                            "request_hash": policy_hash(request),
                            "disposition": disposition,
                            "state": None,
                            "failure_code": code,
                        }
                    )
                    await self._append_outcome(connection, outcome)
        except (PersistenceError, ValueError, TypeError, asyncio.CancelledError):
            original.add_note("POLICY_OPERATOR_FAILURE_RETENTION_UNCERTAIN")
