"""Owned terminal commands: inference outside transactions, canonical CAS plus pending outbox.

Reservations and preparations are append-only observations. Neither imported bytes
nor a parsed success flag can enter the private canonical publication path.
"""

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import rfc8785
from pydantic import TypeAdapter
from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection, RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import common_policy_version
from incident_platform.output.common_validator import CommonSources
from incident_platform.output.policy import acceptance_policy_version
from incident_platform.output.terminal import (
    TerminalAssessment,
    TerminalOutput2Binding,
    TerminalPreparation,
    canonical_terminal_assessment,
    prepare_output2_terminal,
    prepare_output3_terminal,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.records import (
    checked_bytes,
    checked_id,
    source_document,
    storage_digest,
)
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
from incident_platform.persistence.terminal_records import (
    CommandAcceptance,
    OperatorAuthorization,
    OperatorAuthorizationPort,
    OperatorIntent,
    Output2Intent,
    PendingTerminalEvent,
    TerminalCommandOutcome,
    TerminalCommandPreparation,
    TerminalCommandRequest,
    TerminalExecutionOwner,
)
from incident_platform.persistence.terminal_sources import load_terminal_sources
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.binding import StateBinding, StateHashRef, bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import (
    OperatorAudit,
    ProposedOutputReference,
    TerminalBinding,
    TerminalDecision,
    TerminalDelta,
    TerminalRecord,
    TerminalState,
    bind_terminal_state,
    canonical_terminal_record,
    load_terminal_delta,
    load_terminal_state,
    terminal_hash,
)
from incident_platform.state.terminal_transition import apply_terminal_delta


def _wire(value: TerminalRecord) -> bytes:
    return rfc8785.dumps(type(value).model_validate(value).model_dump(mode="json"))


def _digest(raw: bytes) -> StateHashRef:
    return StateHashRef(
        value=storage_digest(raw),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
    )


def _document[T: TerminalRecord](row: RowMapping, model: type[T]) -> T:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    result = model.model_validate(strict_json_loads(raw))
    if _wire(result) != raw:
        raise PersistenceError(
            "TERMINAL_STORAGE_MISMATCH", "stored command document is not exact canonical content"
        )
    return result


def _lifecycle(row: RowMapping) -> IncidentState | TerminalState:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    document = strict_json_loads(raw)
    if not isinstance(document, dict) or document.get("schema_version") != "2.0.0":
        return _state(row)
    state = load_terminal_state(raw)
    binding = bind_terminal_state(state)
    if (binding.run_id, binding.incident_id, binding.state_version, binding.state_hash.value) != (
        row["run_id"],
        row["incident_id"],
        row["state_version"],
        row["state_hash"],
    ):
        raise PersistenceError(
            "TERMINAL_STORAGE_MISMATCH", "State2 index differs from canonical document"
        )
    return state


async def _current(
    connection: AsyncConnection, run_id: str, incident_id: str, *, lock: bool
) -> IncidentState | TerminalState:
    query = select(incident_heads).where(_scope(incident_heads, run_id, incident_id))
    head = (
        (await connection.execute(query.with_for_update() if lock else query))
        .mappings()
        .one_or_none()
    )
    if head is None:
        raise PersistenceError(
            "INCIDENT_NOT_REGISTERED", "terminal command needs a canonical incident"
        )
    row = (
        (
            await connection.execute(
                select(state_versions).where(
                    _scope(state_versions, run_id, incident_id),
                    state_versions.c.state_version == head["state_version"],
                )
            )
        )
        .mappings()
        .one()
    )
    return _lifecycle(row)


def _binding(state: IncidentState | TerminalState) -> StateBinding | TerminalBinding:
    return (
        bind_terminal_state(state)
        if isinstance(state, TerminalState)
        else bind_incident_state(state)
    )


class TerminalCommandStore:
    def __init__(
        self,
        sources: SourceObservationStore,
        *,
        service_id: str,
        clock: Callable[[], str],
        execution_owner: TerminalExecutionOwner,
        full_output_analysis: TerminalOutput2Binding | None = None,
        output3: CommonAcceptanceBinding | None = None,
        operators: OperatorAuthorizationPort | None = None,
    ) -> None:
        self._sources, self._engine = sources, sources.engine
        self._service_id, self._clock = checked_id(service_id), clock
        # Only installed policy/assessor are used; all runtime source ports below
        # are independently loaded from the actual canonical DB and receipt ledger.
        self._output2 = None if full_output_analysis is None else full_output_analysis.checked()
        self._output3 = None if output3 is None else output3.checked()
        self._operators = operators
        self._execution_owner = execution_owner

    def _request(self, value: TerminalCommandRequest) -> TerminalCommandRequest:
        request = TerminalCommandRequest.model_validate(source_document(value))
        if request.service_id != self._service_id:
            raise PersistenceError(
                "TERMINAL_INSTALLATION_MISMATCH", "request names another command service"
            )
        intent = request.intent
        if isinstance(intent, Output2Intent):
            if self._output2 is None or acceptance_policy_version(
                intent.policy
            ) != acceptance_policy_version(self._output2.bundle):
                raise PersistenceError(
                    "TERMINAL_INSTALLATION_MISMATCH",
                    "output2 request differs from installed policy",
                )
            if (
                intent.context.policy != intent.policy.policy
                or intent.context.handoff_decision_requested
                != intent.policy.handoff_decision_requested
            ):
                raise PersistenceError(
                    "TERMINAL_INSTALLATION_MISMATCH",
                    "output2 context differs from installed policy",
                )
        elif not isinstance(intent, OperatorIntent):
            if self._output3 is None or common_policy_version(
                intent.context.bundle
            ) != common_policy_version(self._output3.bundle):
                raise PersistenceError(
                    "TERMINAL_INSTALLATION_MISMATCH",
                    "output3 request differs from installed policy",
                )
        elif self._operators is None:
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_UNAVAILABLE",
                "authenticated operator owner is not installed",
            )
        if not isinstance(intent, OperatorIntent):
            limit = (
                intent.policy.policy.max_raw_output_chars
                if isinstance(intent, Output2Intent)
                else intent.context.bundle.policy.max_raw_output_chars
            )
            if len(rfc8785.dumps(intent.candidate.model_dump(mode="json"))) > limit:
                raise PersistenceError(
                    "TERMINAL_CANDIDATE_TOO_LARGE", "candidate exceeds installed acceptance bound"
                )
        return request

    async def current(self, run_id: str, incident_id: str) -> IncidentState | TerminalState:
        async with read_transaction(self._engine) as connection:
            return await _current(
                connection, checked_id(run_id), checked_id(incident_id), lock=False
            )

    async def outcome(self, command_id: str) -> TerminalCommandOutcome | None:
        """Independent uncertain-COMMIT reconciliation, not fresh acceptance."""
        async with read_transaction(self._engine) as connection:
            return await self._outcome(connection, checked_id(command_id))

    async def pending_event(self, event_id: str) -> PendingTerminalEvent | None:
        async with read_transaction(self._engine) as connection:
            row = (
                (
                    await connection.execute(
                        select(terminal_outbox).where(
                            terminal_outbox.c.event_id == checked_id(event_id)
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                return None
            event = _document(row, PendingTerminalEvent)
            if (
                event.event_id,
                event.command_id,
                event.state.run_id,
                event.state.incident_id,
                event.state.state_version,
            ) != (
                row["event_id"],
                row["command_id"],
                row["run_id"],
                row["incident_id"],
                row["state_version"],
            ):
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH", "outbox index differs from pending event"
                )
            outcome = await self._outcome(connection, event.command_id)
            if (
                outcome is None
                or outcome.state is None
                or bind_terminal_state(outcome.state) != event.state
            ):
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH", "outbox has no matching committed State"
                )
            return event

    async def submit(self, value: TerminalCommandRequest) -> TerminalCommandOutcome:
        request = self._request(value)
        existing, created_at = await self._reserve(request)
        if existing is not None:
            return existing
        try:
            prepared = await self._prepare(request, created_at)
            await self._retain_preparation(request, prepared)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if "COMMIT_OUTCOME_UNKNOWN" not in getattr(exc, "__notes__", ()):
                try:
                    await self._failure(request, "cancelled", "TERMINAL_CANCELLED")
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("TERMINAL_CANCELLATION_RETENTION_UNCERTAIN")
            raise
        except Exception as exc:
            try:
                await self._failure(
                    request,
                    "failed",
                    exc.code
                    if isinstance(exc, PersistenceError)
                    else "TERMINAL_PREPARATION_FAILURE",
                )
            except (PersistenceError, asyncio.CancelledError):
                exc.add_note("TERMINAL_FAILURE_RETENTION_UNCERTAIN")
            raise
        return await self._finish(request)

    async def resume_prepared(self, value: TerminalCommandRequest) -> TerminalCommandOutcome:
        """No inference redispatch: only an owned saved preparation can finish."""
        return await self._finish(self._request(value))

    async def _reserve(
        self, request: TerminalCommandRequest
    ) -> tuple[TerminalCommandOutcome | None, str]:
        async with write_transaction(self._engine) as connection:
            return await self._reserve_on(connection, request)

    async def _reserve_on(
        self, connection: AsyncConnection, request: TerminalCommandRequest
    ) -> tuple[TerminalCommandOutcome | None, str]:
        before, raw = request.before, _wire(request)
        current = await _current(connection, before.run_id, before.incident_id, lock=True)
        known = (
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
        if known is not None:
            retained = _document(known, TerminalCommandRequest)
            if _wire(retained) != raw:
                raise PersistenceError(
                    "TERMINAL_COMMAND_CONFLICT", "command ID belongs to different intent"
                )
            await self._owned_request(connection, request)
            outcome = await self._outcome(connection, request.command_id)
            if outcome is None:
                raise PersistenceError(
                    "TERMINAL_COMMAND_PENDING",
                    "resolve the existing reservation; never redispatch inference",
                )
            return outcome, cast(str, known["created_at"])
        if _binding(current) != before:
            raise PersistenceError(
                "TERMINAL_STALE_STATE", "terminal command must use the exact canonical head"
            )
        if (
            await connection.execute(
                select(commit_receipts.c.receipt_id).where(
                    commit_receipts.c.receipt_id == request.command_id
                )
            )
        ).first() is not None:
            raise PersistenceError(
                "TERMINAL_COMMAND_CONFLICT", "receipt ID is already owned by another command"
            )
        created = TypeAdapter(UtcTimestamp).validate_python(self._clock())
        await connection.execute(
            insert(terminal_commands).values(
                command_id=request.command_id,
                run_id=before.run_id,
                incident_id=before.incident_id,
                state_version=before.state_version,
                created_at=created,
                document=raw,
                storage_sha256=storage_digest(raw),
            )
        )
        return None, created

    async def _prepare(
        self, request: TerminalCommandRequest, created: str
    ) -> TerminalCommandPreparation:
        intent = request.intent
        if isinstance(intent, OperatorIntent):
            return await self._prepare_operator(request, created)
        async with write_transaction(self._engine) as connection:
            current = await _current(
                connection, request.before.run_id, request.before.incident_id, lock=True
            )
            if _binding(current) != request.before:
                raise PersistenceError(
                    "TERMINAL_STALE_STATE", "active basis changed before assessment"
                )
            loaded = await load_terminal_sources(self._sources, connection, request)
            material = loaded.material(request)
            await connection.run_sync(self._verify_execution_on, request)
        # No database connection/transaction remains open during model assessment.
        if isinstance(intent, Output2Intent):
            assert self._output2 is not None
            binding = replace(
                self._output2,
                sources=loaded.reader,
                evaluations=loaded.evaluations,
                contexts=loaded.contexts,
            )
            proposal = await prepare_output2_terminal(
                intent.candidate,
                loaded.state,
                intent.context,
                binding=binding,
                assessment_id=request.command_id,
                decision_id=request.command_id,
                reason=request.reason,
            )
        else:
            assert self._output3 is not None
            common = replace(
                self._output3,
                sources=CommonSources(
                    state_sources=loaded.reader,
                    state_evaluation_owner=loaded.evaluations,
                    state_context=loaded.contexts,
                ),
            )
            proposal = await prepare_output3_terminal(
                intent.candidate,
                loaded.state,
                intent.context,
                binding=common,
                assessment_id=request.command_id,
                decision_id=request.command_id,
                reason=request.reason,
            )
        return self._prepared_acceptance(request, created, proposal, material)

    def _prepared_acceptance(
        self,
        request: TerminalCommandRequest,
        created: str,
        proposal: TerminalPreparation,
        material: bytes,
    ) -> TerminalCommandPreparation:
        intent = request.intent
        assert not isinstance(intent, OperatorIntent)
        result = proposal.result
        observation: dict[str, object] = {
            "kind": intent.kind,
            "context": intent.context,
            "candidate": intent.candidate,
            "output": result.output,
            "judgments": () if result.verification is None else result.verification.judgments,
        }
        if isinstance(intent, Output2Intent):
            observation["policy"] = intent.policy
        acceptance = CommandAcceptance.model_validate(
            {
                "outcome": result.outcome,
                "observation": observation,
                "violations": [v.to_dict() for v in result.violations],
                "operator_decision_requested": result.operator_decision_requested,
            }
        )
        return self._observed_preparation(
            request, created, proposal.assessment, acceptance, proposal.decision, material
        )

    def _observed_preparation(
        self, request: TerminalCommandRequest, created: str,
        assessment: TerminalAssessment | None, acceptance: CommandAcceptance,
        decision: TerminalDecision | None, material: bytes,
    ) -> TerminalCommandPreparation:
        """Private conversion of observations from an independently owned live producer."""
        delta = None
        if decision is not None:
            delta = TerminalDelta.model_validate(
                {
                    "schema_id": "state_delta",
                    "schema_version": "2.0.0",
                    "delta_id": request.delta_id,
                    "run_id": request.before.run_id,
                    "incident_id": request.before.incident_id,
                    "from_state_version": request.before.state_version,
                    "to_state_version": request.before.state_version + 1,
                    "before": request.before,
                    "actor": {"kind": "service", "actor_id": self._service_id, "role": None},
                    "cause": request.reason,
                    "created_at": created,
                    "transition_rules_version": "terminal-state-transition-r1",
                    "change": {"operation": "finalize_incident", "decision": decision},
                }
            )
        return TerminalCommandPreparation(
            schema_id="terminal_command_preparation",
            schema_version="1.0.0",
            command_id=request.command_id,
            request_hash=_digest(_wire(request)),
            delta=delta,
            assessment=assessment,
            acceptance=acceptance,
            authorization=None,
            source_material=material.decode(),
        )

    async def _prepare_operator(
        self, request: TerminalCommandRequest, created: str
    ) -> TerminalCommandPreparation:
        assert isinstance(request.intent, OperatorIntent) and self._operators is not None
        async with read_transaction(self._engine) as connection:
            current = await _current(
                connection, request.before.run_id, request.before.incident_id, lock=False
            )
        if not isinstance(current, TerminalState) or bind_terminal_state(current) != request.before:
            raise PersistenceError(
                "TERMINAL_STALE_STATE", "operator command requires the exact terminal head"
            )
        authorization = OperatorAuthorization.model_validate(
            source_document(
                self._operators.authorize(
                    TerminalCommandRequest.model_validate(source_document(request))
                )
            )
        )
        self._authorization(request, authorization)
        proposed = request.intent.proposed_revision
        reference = None
        if proposed is not None:
            if proposed.basis.kind != "state" or proposed.basis.state != current.active_basis:
                raise PersistenceError(
                    "OPERATOR_REVISION_BASIS",
                    "revision must preserve original terminal knowledge basis",
                )
            reference = ProposedOutputReference(
                schema_id=proposed.schema_id,
                schema_version=proposed.schema_version,
                artifact_hash=_digest(rfc8785.dumps(proposed.model_dump(mode="json"))),
            )
        audit = OperatorAudit(
            schema_id="terminal_operator_audit",
            schema_version="1.0.0",
            audit_id=request.command_id,
            before=request.intent.before,
            terminal_decision_id=current.terminal.decision_id,
            actor_id=authorization.actor_id,
            authorization_id=authorization.authorization_id,
            authorization_source=authorization.source_id,
            authorization_policy_version=authorization.policy_version,
            decision=request.intent.decision,
            reason=request.reason,
            created_at=created,
            proposed_revision=reference,
        )
        delta = TerminalDelta.model_validate(
            {
                "schema_id": "state_delta",
                "schema_version": "2.0.0",
                "delta_id": request.delta_id,
                "run_id": request.before.run_id,
                "incident_id": request.before.incident_id,
                "from_state_version": request.before.state_version,
                "to_state_version": request.before.state_version + 1,
                "before": request.before,
                "actor": {"kind": "operator", "actor_id": authorization.actor_id, "role": None},
                "cause": request.reason,
                "created_at": created,
                "transition_rules_version": "terminal-state-transition-r1",
                "change": {"operation": "record_operator_decision", "audit": audit},
            }
        )
        return TerminalCommandPreparation(
            schema_id="terminal_command_preparation",
            schema_version="1.0.0",
            command_id=request.command_id,
            request_hash=_digest(_wire(request)),
            delta=delta,
            assessment=None,
            acceptance=None,
            authorization=authorization,
            source_material="",
        )

    def _authorization(
        self, request: TerminalCommandRequest, authorization: OperatorAuthorization
    ) -> None:
        if self._operators is None or authorization.request_hash != _digest(_wire(request)):
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "installed authorization differs from exact command intent",
            )

    def _verify_execution_on(self, connection: Connection, request: TerminalCommandRequest) -> None:
        selected = TerminalCommandRequest.model_validate(source_document(request))
        expected = _wire(selected)
        checked = self._execution_owner.verify_on(connection, selected)
        if inspect.iscoroutine(checked):
            checked.close()
        if checked is not None or _wire(selected) != expected:
            raise PersistenceError(
                "TERMINAL_EXECUTION_MISMATCH",
                "execution owner did not preserve exact context/count binding",
            )

    def _verify_operator_on(
        self,
        connection: Connection,
        request: TerminalCommandRequest,
        authorization: OperatorAuthorization,
    ) -> None:
        assert self._operators is not None
        selected_request = TerminalCommandRequest.model_validate(source_document(request))
        selected_authorization = OperatorAuthorization.model_validate(
            source_document(authorization)
        )
        checked = self._operators.verify_on(connection, selected_authorization, selected_request)
        if inspect.iscoroutine(checked):
            checked.close()
        if (
            checked is not None
            or _wire(selected_request) != _wire(request)
            or _wire(selected_authorization) != _wire(authorization)
        ):
            raise PersistenceError(
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "transaction owner changed the exact authorization scope",
            )

    async def _retain_preparation(
        self, request: TerminalCommandRequest, prepared: TerminalCommandPreparation
    ) -> None:
        async with write_transaction(self._engine) as connection:
            await self._retain_preparation_on(connection, request, prepared)

    async def _retain_preparation_on(
        self, connection: AsyncConnection, request: TerminalCommandRequest,
        prepared: TerminalCommandPreparation,
    ) -> None:
        raw = _wire(prepared)
        await self._owned_request(connection, request)
        await connection.execute(
            insert(terminal_preparations).values(
                command_id=request.command_id, document=raw, storage_sha256=storage_digest(raw)
            )
        )

    async def _owned_request(
        self, connection: AsyncConnection, request: TerminalCommandRequest
    ) -> RowMapping:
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
        if row is None or _wire(_document(row, TerminalCommandRequest)) != _wire(request):
            raise PersistenceError(
                "TERMINAL_COMMAND_NOT_OWNED", "original exact command reservation is unavailable"
            )
        if (row["run_id"], row["incident_id"], row["state_version"]) != (
            request.before.run_id,
            request.before.incident_id,
            request.before.state_version,
        ):
            raise PersistenceError(
                "TERMINAL_STORAGE_MISMATCH", "command index differs from original basis"
            )
        TypeAdapter(UtcTimestamp).validate_python(row["created_at"])
        return row

    async def _finish(self, request: TerminalCommandRequest) -> TerminalCommandOutcome:
        try:
            return await self._finish_transaction(request)
        except CommitOutcomeUnknown:
            raise
        except asyncio.CancelledError as exc:
            if "COMMIT_OUTCOME_UNKNOWN" not in getattr(exc, "__notes__", ()):
                try:
                    await self._failure(request, "cancelled", "TERMINAL_CANCELLED")
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("TERMINAL_CANCELLATION_RETENTION_UNCERTAIN")
            raise
        except PersistenceError as exc:
            # Missing/uncertain preparation and storage integrity failures are not
            # evidence that an in-flight owned command definitively failed.
            if exc.code in {
                "TERMINAL_STALE_STATE",
                "TERMINAL_SOURCE_DRIFT",
                "TERMINAL_SOURCE_REJECTED",
                "TERMINAL_EXECUTION_MISMATCH",
                "OPERATOR_DENIED",
                "OPERATOR_AUTHORIZATION_MISMATCH",
                "OPERATOR_AUTHORIZATION_UNAVAILABLE",
            }:
                try:
                    await self._failure(
                        request,
                        "failed",
                        exc.code
                        if isinstance(exc, PersistenceError)
                        else "TERMINAL_PREPARATION_FAILURE",
                    )
                except (PersistenceError, asyncio.CancelledError):
                    exc.add_note("TERMINAL_FAILURE_RETENTION_UNCERTAIN")
            raise

    async def _finish_transaction(self, request: TerminalCommandRequest) -> TerminalCommandOutcome:
        before = request.before
        async with write_transaction(self._engine) as connection:
            current = await _current(connection, before.run_id, before.incident_id, lock=True)
            reservation = await self._owned_request(connection, request)
            known = await self._outcome(connection, request.command_id)
            if known is not None:
                return known
            row = (
                (
                    await connection.execute(
                        select(terminal_preparations).where(
                            terminal_preparations.c.command_id == request.command_id
                        )
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise PersistenceError(
                    "TERMINAL_PREPARATION_UNAVAILABLE",
                    "never redispatch an unresolved command reservation",
                )
            prepared = _document(row, TerminalCommandPreparation)
            if prepared.command_id != request.command_id or prepared.request_hash != _digest(
                _wire(request)
            ):
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH", "preparation belongs to another exact command"
                )
            if prepared.delta is not None:
                delta = prepared.delta
                if (delta.delta_id, delta.before, delta.cause, delta.created_at) != (
                    request.delta_id,
                    before,
                    request.reason,
                    reservation["created_at"],
                ):
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH", "prepared delta differs from original intent"
                    )
            if prepared.delta is None:
                if prepared.acceptance is None or prepared.acceptance.outcome in {
                    "accepted_recommendation",
                    "human_handoff",
                }:
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "terminal acceptance requires its produced delta",
                    )
                if prepared.acceptance.outcome in {"failed", "cancelled"}:
                    return await self._append_outcome(
                        connection,
                        request,
                        prepared.acceptance.outcome,
                        None,
                        "TERMINAL_ACCEPTANCE_FAILED"
                        if prepared.acceptance.outcome == "failed"
                        else "TERMINAL_CANCELLED",
                    )
                return await self._append_outcome(connection, request, "not_terminal", None)
            if _binding(current) != before:
                raise PersistenceError(
                    "TERMINAL_STALE_STATE", "canonical head changed during preparation"
                )
            if isinstance(request.intent, OperatorIntent):
                if prepared.authorization is None:
                    raise PersistenceError(
                        "OPERATOR_AUTHORIZATION_UNAVAILABLE",
                        "owned authorization preparation required",
                    )
                self._authorization(request, prepared.authorization)
                change = prepared.delta.change
                if change.operation != "record_operator_decision" or (
                    change.audit.audit_id,
                    change.audit.actor_id,
                    change.audit.authorization_id,
                    change.audit.authorization_source,
                    change.audit.authorization_policy_version,
                    change.audit.decision,
                ) != (
                    request.command_id,
                    prepared.authorization.actor_id,
                    prepared.authorization.authorization_id,
                    prepared.authorization.source_id,
                    prepared.authorization.policy_version,
                    request.intent.decision,
                ):
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "operator audit differs from owned authorization and intent",
                    )
                revision = request.intent.proposed_revision
                expected_revision = (
                    None
                    if revision is None
                    else ProposedOutputReference(
                        schema_id=revision.schema_id,
                        schema_version=revision.schema_version,
                        artifact_hash=_digest(rfc8785.dumps(revision.model_dump(mode="json"))),
                    )
                )
                if change.audit.proposed_revision != expected_revision:
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "operator revision differs from original intent",
                    )
            else:
                if prepared.assessment is None or prepared.acceptance is None:
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH", "owned acceptance observation required"
                    )
                loaded = await load_terminal_sources(self._sources, connection, request)
                if loaded.material(request).decode() != prepared.source_material:
                    raise PersistenceError(
                        "TERMINAL_SOURCE_DRIFT",
                        "original claim or permission material changed before canonical commit",
                    )
                if (
                    prepared.acceptance.outcome != prepared.assessment.outcome
                    or rfc8785.dumps(prepared.acceptance.observation.model_dump(mode="json"))
                    != rfc8785.dumps(prepared.assessment.observation.model_dump(mode="json"))
                    or prepared.assessment.assessment_id != request.command_id
                    or prepared.assessment.observation.candidate != request.intent.candidate
                    or prepared.assessment.observation.context != request.intent.context
                ):
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "original acceptance differs from requested candidate/context",
                    )
                change = prepared.delta.change
                if (
                    change.operation != "finalize_incident"
                    or change.decision.assessment.artifact_hash
                    != _digest(canonical_terminal_assessment(prepared.assessment))
                ):
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "terminal decision differs from original acceptance",
                    )
                if (
                    change.decision.decision_id,
                    change.decision.outcome,
                    change.decision.reason,
                    prepared.delta.actor.actor_id,
                ) != (
                    request.command_id,
                    prepared.assessment.outcome,
                    request.reason,
                    self._service_id,
                ):
                    raise PersistenceError(
                        "TERMINAL_STORAGE_MISMATCH",
                        "terminal decision semantics differ from owned acceptance",
                    )
            state = apply_terminal_delta(current, prepared.delta)
            await self._publish(connection, request, prepared.delta, state)
            outcome = await self._append_outcome(connection, request, "committed", state)
            audit = (
                prepared.delta.change.audit
                if prepared.delta.change.operation == "record_operator_decision"
                else None
            )
            event = PendingTerminalEvent(
                schema_id="terminal_outbox_event",
                schema_version="1.0.0",
                event_id=request.event_id,
                command_id=request.command_id,
                state=bind_terminal_state(state),
                terminal_decision_id=state.terminal.decision_id,
                operator_audit=audit,
                delivery_status="pending",
            )
            raw = _wire(event)
            await connection.execute(
                insert(terminal_outbox).values(
                    event_id=event.event_id,
                    command_id=request.command_id,
                    run_id=state.run_id,
                    incident_id=state.incident_id,
                    state_version=state.state_version,
                    document=raw,
                    storage_sha256=storage_digest(raw),
                )
            )
            # Last publication guard after all awaited DB preparation. An installed
            # operator owner must lock/check its actual authorization on this same
            # transaction; no detached string/hash is an authorization capability.
            if isinstance(request.intent, OperatorIntent):
                assert self._operators is not None and prepared.authorization is not None
                await connection.run_sync(self._verify_operator_on, request, prepared.authorization)
            else:
                await connection.run_sync(self._verify_execution_on, request)
                if loaded.material(request).decode() != prepared.source_material:
                    raise PersistenceError(
                        "TERMINAL_SOURCE_DRIFT", "source authority changed before publication"
                    )
                # Material callbacks must not change installed execution/profile
                # ownership after its preceding check, while rollback is possible.
                await connection.run_sync(self._verify_execution_on, request)
        return outcome

    async def _publish(
        self,
        connection: AsyncConnection,
        request: TerminalCommandRequest,
        delta: TerminalDelta,
        state: TerminalState,
    ) -> None:
        raw_delta, raw_state = canonical_terminal_record(delta), canonical_terminal_record(state)
        await connection.execute(
            insert(state_deltas).values(
                run_id=state.run_id,
                incident_id=state.incident_id,
                delta_id=delta.delta_id,
                from_state_version=delta.from_state_version,
                to_state_version=delta.to_state_version,
                document=raw_delta,
                storage_sha256=storage_digest(raw_delta),
            )
        )
        await connection.execute(
            insert(state_versions).values(
                run_id=state.run_id,
                incident_id=state.incident_id,
                state_version=state.state_version,
                producing_delta_id=delta.delta_id,
                state_hash=terminal_hash(state).value,
                document=raw_state,
                storage_sha256=storage_digest(raw_state),
            )
        )
        updated = await connection.execute(
            update(incident_heads)
            .where(
                _scope(incident_heads, state.run_id, state.incident_id),
                incident_heads.c.state_version == delta.from_state_version,
            )
            .values(state_version=state.state_version)
        )
        if updated.rowcount != 1:
            raise PersistenceError(
                "TERMINAL_STALE_STATE", "canonical head CAS did not update exactly one incident"
            )
        await connection.execute(
            insert(commit_receipts).values(
                receipt_id=request.command_id,
                run_id=state.run_id,
                incident_id=state.incident_id,
                to_state_version=state.state_version,
                delta_id=delta.delta_id,
            )
        )

    async def _failure(
        self, request: TerminalCommandRequest, disposition: str, failure_code: str
    ) -> None:
        async with write_transaction(self._engine) as connection:
            await _current(connection, request.before.run_id, request.before.incident_id, lock=True)
            await self._owned_request(connection, request)
            if await self._outcome(connection, request.command_id) is None:
                await self._append_outcome(connection, request, disposition, None, failure_code)

    async def _append_outcome(
        self,
        connection: AsyncConnection,
        request: TerminalCommandRequest,
        disposition: str,
        state: TerminalState | None,
        failure_code: str | None = None,
    ) -> TerminalCommandOutcome:
        result = TerminalCommandOutcome.model_validate(
            {
                "schema_id": "terminal_command_outcome",
                "schema_version": "1.0.0",
                "command_id": request.command_id,
                "request_hash": _digest(_wire(request)),
                "disposition": disposition,
                "state": state,
                "failure_code": failure_code,
            }
        )
        raw = _wire(result)
        await connection.execute(
            insert(terminal_outcomes).values(
                command_id=request.command_id,
                disposition=disposition,
                receipt_id=request.command_id if state is not None else None,
                document=raw,
                storage_sha256=storage_digest(raw),
            )
        )
        return result

    async def _outcome(
        self, connection: AsyncConnection, command_id: str
    ) -> TerminalCommandOutcome | None:
        row = (
            (
                await connection.execute(
                    select(terminal_outcomes).where(terminal_outcomes.c.command_id == command_id)
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            return None
        result = _document(row, TerminalCommandOutcome)
        if result.command_id != command_id or result.disposition != row["disposition"]:
            raise PersistenceError(
                "TERMINAL_STORAGE_MISMATCH", "outcome index differs from original command"
            )
        owned = (
            (
                await connection.execute(
                    select(terminal_commands).where(terminal_commands.c.command_id == command_id)
                )
            )
            .mappings()
            .one()
        )
        request = _document(owned, TerminalCommandRequest)
        await self._owned_request(connection, request)
        if request.command_id != command_id or result.request_hash != _digest(_wire(request)):
            raise PersistenceError(
                "TERMINAL_STORAGE_MISMATCH", "outcome differs from original request"
            )
        if result.state is not None:
            receipt = (
                (
                    await connection.execute(
                        select(commit_receipts).where(commit_receipts.c.receipt_id == command_id)
                    )
                )
                .mappings()
                .one()
            )
            delta_row = (
                (
                    await connection.execute(
                        select(state_deltas).where(
                            _scope(state_deltas, result.state.run_id, result.state.incident_id),
                            state_deltas.c.delta_id == receipt["delta_id"],
                        )
                    )
                )
                .mappings()
                .one()
            )
            delta = load_terminal_delta(
                checked_bytes(
                    cast(bytes, delta_row["document"]), cast(str, delta_row["storage_sha256"])
                )
            )
            if delta.delta_id != request.delta_id or delta.before != request.before:
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH", "committed delta differs from original command"
                )
            if (
                receipt["run_id"],
                receipt["incident_id"],
                receipt["to_state_version"],
                receipt["delta_id"],
            ) != (
                delta.run_id,
                delta.incident_id,
                delta.to_state_version,
                delta.delta_id,
            ) or (
                delta_row["run_id"],
                delta_row["incident_id"],
                delta_row["from_state_version"],
                delta_row["to_state_version"],
            ) != (
                delta.run_id,
                delta.incident_id,
                delta.from_state_version,
                delta.to_state_version,
            ):
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH",
                    "canonical receipt/delta index differs from retained transition",
                )
            prior_row = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            _scope(state_versions, delta.run_id, delta.incident_id),
                            state_versions.c.state_version == delta.from_state_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            state_row = (
                (
                    await connection.execute(
                        select(state_versions).where(
                            _scope(state_versions, delta.run_id, delta.incident_id),
                            state_versions.c.state_version == delta.to_state_version,
                        )
                    )
                )
                .mappings()
                .one()
            )
            if (
                apply_terminal_delta(_lifecycle(prior_row), delta) != result.state
                or _lifecycle(state_row) != result.state
            ):
                raise PersistenceError(
                    "TERMINAL_STORAGE_MISMATCH", "committed outcome differs from canonical history"
                )
        return result
