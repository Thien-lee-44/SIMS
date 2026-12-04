"""Read and check saved final decisions and their history.

These Python values are not a new wire format or an import/resume capability.
An absent outcome remains unknown. Check the original command before retrying.
An outbox entry shows what is queued to send. Check delivery separately. Execution/source references remain
references; this reader does not rerun acceptance or authenticate an operator.
"""

from dataclasses import dataclass
from typing import cast

from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.output.acceptance import ACCEPTANCE_REJECTED
from incident_platform.output.final_decision import decision_assessment_json_bytes
from incident_platform.persistence.decisions.final_decision_commands import (
    DecisionCommandStore,
    _binding,
    _digest,
    _document,
    _lifecycle,
    _wire,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_NOT_FINISHED,
    DecisionCommandOutcome,
    DecisionCommandPreparation,
    DecisionCommandRequest,
    DecisionEventToSend,
    OperatorIntent,
)
from incident_platform.persistence.errors import INCIDENT_NOT_REGISTERED, PersistenceError
from incident_platform.persistence.records import checked_bytes, checked_id, source_document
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
from incident_platform.persistence.state_rows import delta_from_row, incident_scope
from incident_platform.persistence.transaction import read_transaction
from incident_platform.state.delta import StateDelta, parse_state_delta
from incident_platform.state.final_state import (
    DECISION_CHANGE_KIND,
    IncidentDecisionChange,
    IncidentDecisionState,
    ProposedOutputReference,
    bind_incident_decision_state,
    decision_record_json_bytes,
    load_incident_decision_change,
)
from incident_platform.state.finish_incident import apply_incident_decision_change
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.model import IncidentState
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
class DecisionCommandHistory:
    request: DecisionCommandRequest
    created_at: str
    preparation: DecisionCommandPreparation | None
    outcome: DecisionCommandOutcome | None
    event_to_send: DecisionEventToSend | None


@dataclass(frozen=True)
class DecisionHistory:
    """Records from the first state to the current state, read in one transaction.

    States and deltas are ordered by version. Commands are ordered by ID, not
    execution time. This is structural evidence, not portable durable authority.
    """

    states: tuple[IncidentState | IncidentDecisionState, ...]
    deltas: tuple[StateDelta | IncidentDecisionChange, ...]
    receipts: tuple[HistoryReceipt, ...]
    commands: tuple[DecisionCommandHistory, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PersistenceError("DECISION_HISTORY_MISMATCH", message)


def _state_bytes(state: IncidentState | IncidentDecisionState) -> bytes:
    return (
        decision_record_json_bytes(state)
        if isinstance(state, IncidentDecisionState)
        else incident_state_json_bytes(state)
    )


def inspect_decision_history(history: DecisionHistory) -> IncidentState | IncidentDecisionState:
    """Check the saved records and return a copy of the latest saved state.

    Every intermediate version is replayed, including the changes made before the final decision
    prefix. No installed source/assessor/operator callback is invoked.
    """
    _require(bool(history.states), "history has no initial State")
    states = tuple(
        IncidentDecisionState.model_validate(state)
        if isinstance(state, IncidentDecisionState)
        else parse_incident_state(source_document(state))
        for state in history.states
    )
    _require(
        isinstance(states[0], IncidentState) and states[0].state_version == 0,
        "history must start at incident state at version zero",
    )
    _require(len(states) == len(history.deltas) + 1, "incomplete version/delta inventory")
    _require(len(history.receipts) == len(history.deltas), "incomplete receipt inventory")
    current = states[0]
    seen: set[str] = set()
    receipt_ids: set[str] = set()
    decision_changes: dict[str, IncidentDecisionChange] = {}
    for delta, expected, receipt in zip(history.deltas, states[1:], history.receipts, strict=True):
        checked = (
            IncidentDecisionChange.model_validate(delta)
            if isinstance(delta, IncidentDecisionChange)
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
            "receipt differs from saved delta",
        )
        if isinstance(checked, IncidentDecisionChange):
            current = apply_incident_decision_change(current, checked)
            decision_changes[receipt.receipt_id] = checked
        else:
            _require(isinstance(current, IncidentState), "An open state change follows a final decision.")
            current = apply_state_delta(cast(IncidentState, current), checked)
        _require(
            _state_bytes(current) == _state_bytes(expected), "replay differs from saved State"
        )
    by_version = {state.state_version: state for state in states}
    command_ids: set[str] = set()
    committed: set[str] = set()
    for item in history.commands:
        request = DecisionCommandRequest.model_validate(source_document(item.request))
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
            else DecisionCommandPreparation.model_validate(source_document(item.preparation))
        )
        outcome = (
            None
            if item.outcome is None
            else DecisionCommandOutcome.model_validate(source_document(item.outcome))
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
                write_stable_json(observed_acceptance.candidate.model_dump(mode="json"))
                == write_stable_json(request.intent.candidate.model_dump(mode="json"))
                and write_stable_json(observed_acceptance.context.model_dump(mode="json"))
                == write_stable_json(request.intent.context.model_dump(mode="json")),
                "acceptance observation differs from original candidate/context",
            )
        if outcome is not None and outcome.disposition == DECISION_NOT_FINISHED:
            _require(
                prepared is not None
                and prepared.delta is None
                and prepared.acceptance is not None
                and prepared.acceptance.outcome in {INFORMATION_REQUIRED, ACCEPTANCE_REJECTED},
                "An outcome that leaves the incident open needs its original preparation.",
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
            decision_change = decision_changes.get(request.command_id)
            _require(
                decision_change is not None and prepared is not None and prepared.delta is not None,
                "committed command lacks exact preparation/receipt/delta",
            )
            assert (
                decision_change is not None and prepared is not None and prepared.delta is not None
            )
            _require(
                decision_record_json_bytes(decision_change)
                == decision_record_json_bytes(prepared.delta),
                "committed and prepared delta differ",
            )
            if decision_change.change.operation == "finalize_incident":
                _require(
                    prepared.assessment is not None and prepared.acceptance is not None,
                    "committed finalization lacks saved assessment/acceptance",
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
                decision = decision_change.change.decision
                _require(
                    (
                        decision.decision_id,
                        decision.outcome,
                        decision.reason,
                        decision_change.actor.actor_id,
                    )
                    == (
                        request.command_id,
                        prepared.assessment.outcome,
                        request.reason,
                        request.service_id,
                    ),
                    "final decision differs from original intent",
                )
                _require(
                    decision_change.change.decision.assessment.artifact_hash
                    == _digest(decision_assessment_json_bytes(prepared.assessment)),
                    "final decision differs from saved assessment",
                )
                _require(
                    prepared.acceptance.outcome == prepared.assessment.outcome
                    and write_stable_json(prepared.acceptance.observation.model_dump(mode="json"))
                    == write_stable_json(prepared.assessment.observation.model_dump(mode="json")),
                    "saved assessment and acceptance differ",
                )
            else:
                _require(
                    isinstance(request.intent, OperatorIntent)
                    and prepared.authorization is not None,
                    "operator audit lacks saved intent/authorization",
                )
                assert isinstance(request.intent, OperatorIntent)
                assert prepared.authorization is not None
                audit = decision_change.change.audit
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
                    "audit differs from saved authorization",
                )
                proposed = request.intent.proposed_revision
                expected_revision = (
                    None
                    if proposed is None
                    else ProposedOutputReference(
                        schema_id=proposed.schema_id,
                        artifact_hash=_digest(write_stable_json(proposed.model_dump(mode="json"))),
                    )
                )
                _require(
                    audit.proposed_revision == expected_revision,
                    "operator revision differs from original intent",
                )
            _require(
                _state_bytes(outcome.state)
                == _state_bytes(by_version[decision_change.to_state_version]),
                "outcome differs from saved State",
            )
            _require(item.event_to_send is not None, "Committed command has no event to send")
            event = DecisionEventToSend.model_validate(source_document(item.event_to_send))
            expected_audit = (
                decision_change.change.audit
                if decision_change.change.operation == "record_operator_decision"
                else None
            )
            _require(
                (
                    event.event_id,
                    event.command_id,
                    event.state,
                    event.decision_id,
                    event.operator_audit,
                )
                == (
                    request.event_id,
                    request.command_id,
                    bind_incident_decision_state(outcome.state),
                    outcome.state.final_decision.decision_id,
                    expected_audit,
                ),
                "The event to send does not match the saved decision.",
            )
        else:
            _require(item.event_to_send is None, "uncommitted command has an outbox event")
    _require(committed == set(decision_changes), "final transition lacks committed command")
    return current


def _read_delta(row: RowMapping) -> StateDelta | IncidentDecisionChange:
    raw = checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    doc = strict_json_loads(raw)
    if not isinstance(doc, dict) or doc.get("schema_id") != DECISION_CHANGE_KIND:
        return delta_from_row(row)
    delta = load_incident_decision_change(raw)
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
        "The saved change index differs from the document.",
    )
    return delta


async def read_decision_history(
    store: DecisionCommandStore,
    run_id: str,
    incident_id: str,
) -> DecisionHistory:
    """Read the saved history in one read-only, repeatable-read transaction."""
    run_id, incident_id = checked_id(run_id), checked_id(incident_id)
    async with read_transaction(store._engine) as connection:
        result = await _read_on(store, connection, run_id, incident_id)
        inspect_decision_history(result)
        return result


async def _read_on(
    store: DecisionCommandStore,
    connection: AsyncConnection,
    run_id: str,
    incident_id: str,
) -> DecisionHistory:
    head = (
        (
            await connection.execute(
                select(incident_heads).where(incident_scope(incident_heads, run_id, incident_id))
            )
        )
        .mappings()
        .one_or_none()
    )
    if head is None:
        raise PersistenceError(INCIDENT_NOT_REGISTERED, "The incident has no saved history.")
    versions = (
        (
            await connection.execute(
                select(state_versions)
                .where(incident_scope(state_versions, run_id, incident_id))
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
                .where(incident_scope(state_deltas, run_id, incident_id))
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
                .where(incident_scope(commit_receipts, run_id, incident_id))
                .order_by(commit_receipts.c.to_state_version)
            )
        )
        .mappings()
        .all()
    )
    commands = (
        (
            await connection.execute(
                select(decision_commands)
                .where(incident_scope(decision_commands, run_id, incident_id))
                .order_by(decision_commands.c.command_id)
            )
        )
        .mappings()
        .all()
    )
    entries = []
    for row in commands:
        request = _document(row, DecisionCommandRequest)
        _require(row["command_id"] == request.command_id, "command index differs from document")
        await store._load_reserved_request(connection, request)
        preparation_row = (
            (
                await connection.execute(
                    select(decision_preparations).where(
                        decision_preparations.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        event_row = (
            (
                await connection.execute(
                    select(decision_outbox).where(
                        decision_outbox.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        event = None if event_row is None else _document(event_row, DecisionEventToSend)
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
                    select(decision_outcomes).where(
                        decision_outcomes.c.command_id == request.command_id
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if outcome_row is not None:
            _require(
                outcome_row["receipt_id"]
                == (request.command_id if outcome_row["disposition"] == DECISION_COMMITTED else None),
                "outcome receipt index differs from original command",
            )
        entries.append(
            DecisionCommandHistory(
                request,
                cast(str, row["created_at"]),
                None
                if preparation_row is None
                else _document(preparation_row, DecisionCommandPreparation),
                await store._outcome(connection, request.command_id),
                event,
            )
        )
    return DecisionHistory(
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
