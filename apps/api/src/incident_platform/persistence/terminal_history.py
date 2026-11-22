"""Detached owned lifecycle reads and offline structural inspection, not authority.

These Python values are not a new wire format or an import/resume capability.
An absent outcome remains unknown: it is not permission to retry. A pending
outbox record does not establish delivery. Execution/source references remain
references; this reader does not rerun acceptance or authenticate an operator.
"""

from dataclasses import dataclass
from typing import cast

import rfc8785
from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.terminal import canonical_terminal_assessment
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id, source_document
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
from incident_platform.persistence.store import _delta, _scope
from incident_platform.persistence.terminal_commands import (
    TerminalCommandStore,
    _binding,
    _digest,
    _document,
    _lifecycle,
    _wire,
)
from incident_platform.persistence.terminal_records import (
    OperatorIntent,
    PendingTerminalEvent,
    TerminalCommandOutcome,
    TerminalCommandPreparation,
    TerminalCommandRequest,
)
from incident_platform.persistence.transaction import read_transaction
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import (
    ProposedOutputReference,
    TerminalDelta,
    TerminalState,
    bind_terminal_state,
    canonical_terminal_record,
    load_terminal_delta,
    parse_terminal,
)
from incident_platform.state.terminal_transition import apply_terminal_delta
from incident_platform.state.transition import apply_state_delta


@dataclass(frozen=True)
class HistoryReceipt:
    """Actual indexed commit association; possessing it grants no capability."""

    receipt_id: str
    run_id: str
    incident_id: str
    to_state_version: int
    delta_id: str


@dataclass(frozen=True)
class TerminalCommandHistory:
    request: TerminalCommandRequest
    created_at: str
    preparation: TerminalCommandPreparation | None
    outcome: TerminalCommandOutcome | None
    pending_event: PendingTerminalEvent | None


@dataclass(frozen=True)
class TerminalHistory:
    """Complete version-zero-to-head records at one owner read snapshot.

    States and deltas are ordered by version. Commands are ordered by ID, not
    execution time. This is structural evidence, not portable durable authority.
    """

    states: tuple[IncidentState | TerminalState, ...]
    deltas: tuple[StateDelta | TerminalDelta, ...]
    receipts: tuple[HistoryReceipt, ...]
    commands: tuple[TerminalCommandHistory, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PersistenceError("TERMINAL_HISTORY_MISMATCH", message)


def _state_bytes(state: IncidentState | TerminalState) -> bytes:
    return (
        canonical_terminal_record(state)
        if isinstance(state, TerminalState)
        else canonical_incident_state_bytes(state)
    )


def inspect_terminal_history(history: TerminalHistory) -> IncidentState | TerminalState:
    """Recheck detached records; return a detached head, never fresh approval.

    Every intermediate version is replayed, including the original Delta1
    prefix. No installed source/assessor/operator callback is invoked.
    """
    _require(bool(history.states), "history has no initial State")
    states = tuple(
        parse_terminal(state, TerminalState, "incident_state", "2.0.0")
        if isinstance(state, TerminalState)
        else parse_incident_state(source_document(state))
        for state in history.states
    )
    _require(
        isinstance(states[0], IncidentState) and states[0].state_version == 0,
        "history must start at original State1 version zero",
    )
    _require(len(states) == len(history.deltas) + 1, "incomplete version/delta inventory")
    _require(len(history.receipts) == len(history.deltas), "incomplete receipt inventory")
    current = states[0]
    seen: set[str] = set()
    receipt_ids: set[str] = set()
    terminal_receipts: dict[str, TerminalDelta] = {}
    for delta, expected, receipt in zip(history.deltas, states[1:], history.receipts, strict=True):
        checked = (
            parse_terminal(delta, TerminalDelta, "state_delta", "2.0.0")
            if isinstance(delta, TerminalDelta)
            else parse_state_delta(source_document(delta))
        )
        _require(checked.delta_id not in seen, "duplicate delta identity")
        seen.add(checked.delta_id)
        _require(receipt.receipt_id not in receipt_ids, "duplicate receipt identity")
        checked_id(receipt.receipt_id)
        _require(type(receipt.to_state_version) is int, "receipt version is not an integer")
        receipt_ids.add(receipt.receipt_id)
        _require(
            (receipt.run_id, receipt.incident_id, receipt.to_state_version, receipt.delta_id)
            == (checked.run_id, checked.incident_id, checked.to_state_version, checked.delta_id),
            "receipt differs from retained delta",
        )
        if isinstance(checked, TerminalDelta):
            current = apply_terminal_delta(current, checked)
            terminal_receipts[receipt.receipt_id] = checked
        else:
            _require(isinstance(current, IncidentState), "Delta1 follows terminal State2")
            current = apply_state_delta(cast(IncidentState, current), checked)
        _require(
            _state_bytes(current) == _state_bytes(expected), "replay differs from retained State"
        )
    by_version = {state.state_version: state for state in states}
    command_ids: set[str] = set()
    committed: set[str] = set()
    for item in history.commands:
        request = TerminalCommandRequest.model_validate(source_document(item.request))
        TypeAdapter(UtcTimestamp).validate_python(item.created_at)
        _require(request.command_id not in command_ids, "duplicate command identity")
        command_ids.add(request.command_id)
        basis = by_version.get(request.before.state_version)
        _require(
            basis is not None and _binding(basis) == request.before,
            "command basis is not in this history",
        )
        prepared = (
            None
            if item.preparation is None
            else TerminalCommandPreparation.model_validate(source_document(item.preparation))
        )
        outcome = (
            None
            if item.outcome is None
            else TerminalCommandOutcome.model_validate(source_document(item.outcome))
        )
        for observed in (prepared, outcome):
            if observed is not None:
                _require(
                    observed.command_id == request.command_id
                    and observed.request_hash == _digest(_wire(request)),
                    "command observation differs from original request",
                )
        if prepared is not None and prepared.acceptance is not None:
            _require(
                not isinstance(request.intent, OperatorIntent),
                "operator intent cannot have a model acceptance observation",
            )
            assert not isinstance(request.intent, OperatorIntent)
            observed_acceptance = prepared.acceptance.observation
            _require(
                rfc8785.dumps(observed_acceptance.candidate.model_dump(mode="json"))
                == rfc8785.dumps(request.intent.candidate.model_dump(mode="json"))
                and rfc8785.dumps(observed_acceptance.context.model_dump(mode="json"))
                == rfc8785.dumps(request.intent.context.model_dump(mode="json")),
                "acceptance observation differs from original candidate/context",
            )
        if outcome is not None and outcome.disposition == "not_terminal":
            _require(
                prepared is not None
                and prepared.delta is None
                and prepared.acceptance is not None
                and prepared.acceptance.outcome in {"information_required", "rejected"},
                "nonterminal outcome lacks its retained nonterminal preparation",
            )
        if prepared is not None and prepared.delta is not None:
            _require(
                prepared.delta.delta_id == request.delta_id
                and prepared.delta.before == request.before
                and prepared.delta.cause == request.reason
                and prepared.delta.created_at == item.created_at,
                "prepared delta differs from original intent",
            )
        if outcome is not None and outcome.state is not None:
            committed.add(request.command_id)
            terminal_delta = terminal_receipts.get(request.command_id)
            _require(
                terminal_delta is not None and prepared is not None and prepared.delta is not None,
                "committed command lacks exact preparation/receipt/delta",
            )
            assert (
                terminal_delta is not None and prepared is not None and prepared.delta is not None
            )
            _require(
                canonical_terminal_record(terminal_delta)
                == canonical_terminal_record(prepared.delta),
                "committed and prepared delta differ",
            )
            if terminal_delta.change.operation == "finalize_incident":
                _require(
                    prepared.assessment is not None and prepared.acceptance is not None,
                    "committed finalization lacks retained assessment/acceptance",
                )
                assert prepared.assessment is not None and prepared.acceptance is not None
                _require(
                    not isinstance(request.intent, OperatorIntent),
                    "operator intent cannot finalize an active State",
                )
                assert not isinstance(request.intent, OperatorIntent)
                _require(
                    prepared.assessment.assessment_id == request.command_id
                    and prepared.assessment.observation.candidate == request.intent.candidate
                    and prepared.assessment.observation.context == request.intent.context,
                    "assessment differs from original candidate/context",
                )
                decision = terminal_delta.change.decision
                _require(
                    (
                        decision.decision_id,
                        decision.outcome,
                        decision.reason,
                        terminal_delta.actor.actor_id,
                    )
                    == (
                        request.command_id,
                        prepared.assessment.outcome,
                        request.reason,
                        request.service_id,
                    ),
                    "terminal decision differs from original intent",
                )
                _require(
                    terminal_delta.change.decision.assessment.artifact_hash
                    == _digest(canonical_terminal_assessment(prepared.assessment)),
                    "terminal decision differs from retained assessment",
                )
                _require(
                    prepared.acceptance.outcome == prepared.assessment.outcome
                    and rfc8785.dumps(prepared.acceptance.observation.model_dump(mode="json"))
                    == rfc8785.dumps(prepared.assessment.observation.model_dump(mode="json")),
                    "retained assessment and acceptance differ",
                )
            else:
                _require(
                    isinstance(request.intent, OperatorIntent)
                    and prepared.authorization is not None,
                    "operator audit lacks retained intent/authorization",
                )
                assert isinstance(request.intent, OperatorIntent)
                assert prepared.authorization is not None
                audit = terminal_delta.change.audit
                grant = prepared.authorization
                _require(
                    (
                        audit.audit_id,
                        audit.actor_id,
                        audit.authorization_id,
                        audit.authorization_source,
                        audit.authorization_policy_version,
                        audit.decision,
                        audit.reason,
                        grant.request_hash,
                    )
                    == (
                        request.command_id,
                        grant.actor_id,
                        grant.authorization_id,
                        grant.source_id,
                        grant.policy_version,
                        request.intent.decision,
                        request.reason,
                        _digest(_wire(request)),
                    ),
                    "audit differs from retained authorization",
                )
                proposed = request.intent.proposed_revision
                expected_revision = (
                    None
                    if proposed is None
                    else ProposedOutputReference(
                        schema_id=proposed.schema_id,
                        schema_version=proposed.schema_version,
                        artifact_hash=_digest(rfc8785.dumps(proposed.model_dump(mode="json"))),
                    )
                )
                _require(
                    audit.proposed_revision == expected_revision,
                    "operator revision differs from original intent",
                )
            _require(
                _state_bytes(outcome.state)
                == _state_bytes(by_version[terminal_delta.to_state_version]),
                "outcome differs from retained State",
            )
            _require(item.pending_event is not None, "committed command lacks pending outbox")
            event = PendingTerminalEvent.model_validate(source_document(item.pending_event))
            expected_audit = (
                terminal_delta.change.audit
                if terminal_delta.change.operation == "record_operator_decision"
                else None
            )
            _require(
                (
                    event.event_id,
                    event.command_id,
                    event.state,
                    event.terminal_decision_id,
                    event.operator_audit,
                )
                == (
                    request.event_id,
                    request.command_id,
                    bind_terminal_state(outcome.state),
                    outcome.state.terminal.decision_id,
                    expected_audit,
                ),
                "pending outbox differs from committed command",
            )
        else:
            _require(item.pending_event is None, "uncommitted command has an outbox event")
    _require(committed == set(terminal_receipts), "terminal transition lacks committed command")
    return current


def _read_delta(row: RowMapping) -> StateDelta | TerminalDelta:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    doc = strict_json_loads(raw)
    if not isinstance(doc, dict) or doc.get("schema_version") != "2.0.0":
        return _delta(row)
    delta = load_terminal_delta(raw)
    _require(
        (
            delta.run_id,
            delta.incident_id,
            delta.from_state_version,
            delta.to_state_version,
            delta.delta_id,
        )
        == (
            row["run_id"],
            row["incident_id"],
            row["from_state_version"],
            row["to_state_version"],
            row["delta_id"],
        ),
        "Delta2 index differs from document",
    )
    return delta


async def read_terminal_history(
    store: TerminalCommandStore,
    run_id: str,
    incident_id: str,
) -> TerminalHistory:
    """Read an installed owner's existing tables in one read-only repeatable snapshot."""
    run_id, incident_id = checked_id(run_id), checked_id(incident_id)
    async with read_transaction(store._engine) as connection:
        result = await _read_on(store, connection, run_id, incident_id)
        inspect_terminal_history(result)
        return result


async def _read_on(
    store: TerminalCommandStore,
    connection: AsyncConnection,
    run_id: str,
    incident_id: str,
) -> TerminalHistory:
    head = (
        (
            await connection.execute(
                select(incident_heads).where(_scope(incident_heads, run_id, incident_id))
            )
        )
        .mappings()
        .one_or_none()
    )
    if head is None:
        raise PersistenceError("INCIDENT_NOT_REGISTERED", "history needs a canonical incident")
    versions = (
        (
            await connection.execute(
                select(state_versions)
                .where(_scope(state_versions, run_id, incident_id))
                .order_by(state_versions.c.state_version)
            )
        )
        .mappings()
        .all()
    )
    deltas = (
        (
            await connection.execute(
                select(state_deltas)
                .where(_scope(state_deltas, run_id, incident_id))
                .order_by(state_deltas.c.to_state_version)
            )
        )
        .mappings()
        .all()
    )
    _require(len(versions) == head["state_version"] + 1, "head/version inventory differs")
    _require(len(deltas) + 1 == len(versions), "incomplete version/delta inventory")
    for version, row in enumerate(versions):
        _require(
            row["state_version"] == version
            and row["producing_delta_id"]
            == (None if version == 0 else deltas[version - 1]["delta_id"]),
            "version origin differs from delta",
        )
    receipts = (
        (
            await connection.execute(
                select(commit_receipts)
                .where(_scope(commit_receipts, run_id, incident_id))
                .order_by(commit_receipts.c.to_state_version)
            )
        )
        .mappings()
        .all()
    )
    commands = (
        (
            await connection.execute(
                select(terminal_commands)
                .where(_scope(terminal_commands, run_id, incident_id))
                .order_by(terminal_commands.c.command_id)
            )
        )
        .mappings()
        .all()
    )
    entries = []
    for row in commands:
        request = _document(row, TerminalCommandRequest)
        _require(row["command_id"] == request.command_id, "command index differs from document")
        await store._owned_request(connection, request)
        preparation_row = (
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
        event_row = (
            (
                await connection.execute(
                    select(terminal_outbox).where(
                        terminal_outbox.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        event = None if event_row is None else _document(event_row, PendingTerminalEvent)
        if event is not None:
            assert event_row is not None
            _require(
                (
                    event.event_id,
                    event.command_id,
                    event.state.run_id,
                    event.state.incident_id,
                    event.state.state_version,
                )
                == (
                    event_row["event_id"],
                    event_row["command_id"],
                    event_row["run_id"],
                    event_row["incident_id"],
                    event_row["state_version"],
                ),
                "outbox index differs from document",
            )
        outcome_row = (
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
        if outcome_row is not None:
            _require(
                outcome_row["receipt_id"]
                == (request.command_id if outcome_row["disposition"] == "committed" else None),
                "outcome receipt index differs from original command",
            )
        entries.append(
            TerminalCommandHistory(
                request,
                cast(str, row["created_at"]),
                None
                if preparation_row is None
                else _document(preparation_row, TerminalCommandPreparation),
                await store._outcome(connection, request.command_id),
                event,
            )
        )
    return TerminalHistory(
        tuple(_lifecycle(row) for row in versions),
        tuple(_read_delta(row) for row in deltas),
        tuple(
            HistoryReceipt(
                cast(str, row["receipt_id"]),
                cast(str, row["run_id"]),
                cast(str, row["incident_id"]),
                cast(int, row["to_state_version"]),
                cast(str, row["delta_id"]),
            )
            for row in receipts
        ),
        tuple(entries),
    )
