"""Offline structural checks: synthetic records never claim durable authority."""

from dataclasses import replace

import pytest
from full_output_fixtures import fixture
from pydantic import ValidationError
from state_fixtures import fire_history, initial_state
from test_terminal_command_boundaries import request, service
from test_terminal_state import full_binding

from incident_platform.output.terminal import prepare_output2_terminal
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.terminal_commands import _digest, _wire
from incident_platform.persistence.terminal_history import (
    HistoryReceipt,
    TerminalCommandHistory,
    TerminalHistory,
    inspect_terminal_history,
)
from incident_platform.persistence.terminal_records import (
    CommandAcceptance,
    PendingTerminalEvent,
    TerminalCommandOutcome,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.terminal import bind_terminal_state
from incident_platform.state.terminal_transition import apply_terminal_delta
from incident_platform.state.transition import apply_state_delta


async def synthetic_history(prefix=False, uncertain=False):
    value = fixture()
    initial = parse_incident_state(value.state)
    active_delta = None
    if prefix:
        from persistence_fixtures import counter_delta

        active_delta = counter_delta(0, run_id=initial.run_id, incident_id=initial.incident_id)
        active = apply_state_delta(initial, active_delta)
        value = fixture(state=active.model_dump(mode="json"))
    original = request(value)
    owner = service(value)
    state = parse_incident_state(value.state)
    from test_common_output3 import Assessor

    prepared = await prepare_output2_terminal(
        original.intent.candidate,
        state,
        original.intent.context,
        binding=full_binding(value, Assessor("uncertain") if uncertain else None),
        assessment_id=original.command_id,
        decision_id=original.command_id,
        reason=original.reason,
    )
    assessment = prepared.assessment
    assert assessment is not None
    acceptance = CommandAcceptance(
        outcome=assessment.outcome,
        observation=assessment.observation,
        violations=assessment.violations,
        operator_decision_requested=assessment.operator_decision_requested,
    )
    created = "2026-10-25T07:00:00.000000Z"
    observation = owner._observed_preparation(
        original,
        created,
        assessment,
        acceptance,
        prepared.decision,
        b'{"synthetic_only":true}',
    )
    delta = observation.delta
    assert delta is not None
    terminal = apply_terminal_delta(state, delta)
    outcome = TerminalCommandOutcome(
        schema_id="terminal_command_outcome",
        schema_version="1.0.0",
        command_id=original.command_id,
        request_hash=_digest(_wire(original)),
        disposition="committed",
        state=terminal,
        failure_code=None,
    )
    event = PendingTerminalEvent(
        schema_id="terminal_outbox_event",
        schema_version="1.0.0",
        event_id=original.event_id,
        command_id=original.command_id,
        state=bind_terminal_state(terminal),
        terminal_decision_id=terminal.terminal.decision_id,
        operator_audit=None,
        delivery_status="pending",
    )
    terminal_receipt = HistoryReceipt(
        original.command_id, state.run_id, state.incident_id, terminal.state_version, delta.delta_id
    )
    return TerminalHistory(
        (state, terminal) if active_delta is None else (initial, state, terminal),
        (delta,) if active_delta is None else (active_delta, delta),
        (terminal_receipt,)
        if active_delta is None
        else (
            HistoryReceipt(
                "active-receipt", initial.run_id, initial.incident_id, 1, active_delta.delta_id
            ),
            terminal_receipt,
        ),
        (TerminalCommandHistory(original, created, observation, outcome, event),),
    )


async def test_detached_inspection_neither_calls_owner_nor_creates_authority():
    history = await synthetic_history()
    assert inspect_terminal_history(history) == history.states[-1]
    assert inspect_terminal_history(history) is not history.states[-1]
    assert history.commands[0].pending_event.delivery_status == "pending"
    assert not hasattr(history, "verified") and not hasattr(history, "resume")


def nonterminal_preparation(item):
    return item.preparation.model_copy(
        update={
            "delta": None,
            "assessment": None,
            "acceptance": item.preparation.acceptance.model_copy(update={"outcome": "rejected"}),
        }
    )


@pytest.mark.parametrize("kind", [None, "failed", "cancelled", "not_terminal"])
async def test_absent_and_noncommitted_outcomes_remain_distinct(kind):
    history = await synthetic_history()
    item = history.commands[0]
    outcome = (
        None
        if kind is None
        else item.outcome.model_copy(
            update={
                "disposition": kind,
                "state": None,
                "failure_code": "SAFE_FAILURE" if kind in {"failed", "cancelled"} else None,
            }
        )
    )
    active = replace(
        history,
        states=history.states[:1],
        deltas=(),
        receipts=(),
        commands=(
            replace(
                item,
                outcome=outcome,
                pending_event=None,
                preparation=nonterminal_preparation(item)
                if kind == "not_terminal"
                else item.preparation,
            ),
        ),
    )
    assert inspect_terminal_history(active) == active.states[0]
    assert active.commands[0].outcome is outcome


@pytest.mark.parametrize(
    "mutation",
    [
        "no_initial",
        "no_delta",
        "no_receipt",
        "wrong_receipt",
        "no_command",
        "no_preparation",
        "no_outcome",
        "no_event",
        "wrong_event",
        "wrong_hash",
        "wrong_basis",
        "wrong_prepared_delta",
        "wrong_assessment",
        "duplicate_command",
        "wrong_created",
        "wrong_outcome",
        "wrong_acceptance",
    ],
)
async def test_structural_omission_and_substitution_fail_closed(mutation):
    history = await synthetic_history()
    item = history.commands[0]
    if mutation == "no_initial":
        history = replace(history, states=())
    elif mutation == "no_delta":
        history = replace(history, deltas=())
    elif mutation == "no_receipt":
        history = replace(history, receipts=())
    elif mutation == "wrong_receipt":
        history = replace(history, receipts=(replace(history.receipts[0], delta_id="foreign"),))
    elif mutation == "no_command":
        history = replace(history, commands=())
    elif mutation == "duplicate_command":
        history = replace(history, commands=(item, item))
    else:
        if mutation == "no_preparation":
            item = replace(item, preparation=None)
        elif mutation == "no_outcome":
            item = replace(item, outcome=None)
        elif mutation == "no_event":
            item = replace(item, pending_event=None)
        elif mutation == "wrong_event":
            item = replace(
                item, pending_event=item.pending_event.model_copy(update={"event_id": "foreign"})
            )
        elif mutation == "wrong_hash":
            item = replace(
                item,
                preparation=item.preparation.model_copy(update={"request_hash": _digest(b"other")}),
            )
        elif mutation == "wrong_basis":
            original = item.request.model_dump(mode="json")
            original["intent"]["context"]["basis"]["state"]["state_hash"]["value"] = "a" * 64
            original["intent"]["candidate"]["basis"] = original["intent"]["context"]["basis"]
            item = replace(item, request=type(item.request).model_validate(original))
        elif mutation == "wrong_prepared_delta":
            item = replace(
                item,
                preparation=item.preparation.model_copy(
                    update={
                        "delta": item.preparation.delta.model_copy(update={"cause": "Other cause"}),
                    }
                ),
            )
        elif mutation == "wrong_assessment":
            item = replace(
                item,
                preparation=item.preparation.model_copy(
                    update={
                        "assessment": item.preparation.assessment.model_copy(
                            update={"assessment_id": "foreign"}
                        ),
                    }
                ),
            )
        elif mutation == "wrong_created":
            item = replace(item, created_at="2026-10-25T08:00:00.000Z")
        elif mutation == "wrong_outcome":
            item = replace(
                item,
                outcome=item.outcome.model_copy(
                    update={
                        "state": item.outcome.state.model_copy(update={"state_version": 2}),
                    }
                ),
            )
        elif mutation == "wrong_acceptance":
            item = replace(
                item,
                preparation=item.preparation.model_copy(
                    update={
                        "acceptance": item.preparation.acceptance.model_copy(
                            update={"outcome": "human_handoff"}
                        ),
                    }
                ),
            )
        history = replace(history, commands=(item,))
    with pytest.raises((PersistenceError, ValidationError)):
        inspect_terminal_history(history)


def test_complete_original_delta1_prefix_and_intermediate_versions_are_checked():
    root = initial_state()
    deltas = tuple(fire_history())
    states = [root]
    for delta in deltas:
        states.append(apply_state_delta(states[-1], delta))
    receipts = tuple(
        HistoryReceipt(f"receipt-{i}", d.run_id, d.incident_id, d.to_state_version, d.delta_id)
        for i, d in enumerate(deltas)
    )
    history = TerminalHistory(tuple(states), deltas, receipts, ())
    assert inspect_terminal_history(history) == states[-1]
    with pytest.raises(PersistenceError):
        inspect_terminal_history(replace(history, states=(states[0], *reversed(states[1:]))))
    with pytest.raises(PersistenceError):
        inspect_terminal_history(replace(history, deltas=tuple(reversed(deltas))))


class Rows:
    def __init__(self, values):
        self.values = values

    def mappings(self):
        return self

    def all(self):
        return self.values

    def one_or_none(self):
        assert len(self.values) <= 1
        return self.values[0] if self.values else None


def read_rows(history):
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.terminal_commands import _binding
    from incident_platform.state.canonical import canonical_incident_state_bytes
    from incident_platform.state.terminal import TerminalState, canonical_terminal_record

    def document(value, raw=None):
        raw = raw if raw is not None else _wire(value)
        return {"document": raw, "storage_sha256": storage_digest(raw)}

    versions = []
    for i, state in enumerate(history.states):
        raw = (
            canonical_terminal_record(state)
            if isinstance(state, TerminalState)
            else canonical_incident_state_bytes(state)
        )
        versions.append(
            {
                **document(state, raw),
                "run_id": state.run_id,
                "incident_id": state.incident_id,
                "state_version": state.state_version,
                "state_hash": _binding(state).state_hash.value,
                "producing_delta_id": None if i == 0 else history.deltas[i - 1].delta_id,
            }
        )
    deltas = [
        {
            **document(d),
            "run_id": d.run_id,
            "incident_id": d.incident_id,
            "delta_id": d.delta_id,
            "from_state_version": d.from_state_version,
            "to_state_version": d.to_state_version,
        }
        for d in history.deltas
    ]
    receipts = [vars(r) for r in history.receipts]
    commands = [
        {
            **document(c.request),
            "command_id": c.request.command_id,
            "run_id": c.request.before.run_id,
            "incident_id": c.request.before.incident_id,
            "state_version": c.request.before.state_version,
            "created_at": c.created_at,
        }
        for c in history.commands
    ]
    queue = [
        [{"state_version": history.states[-1].state_version}],
        versions,
        deltas,
        receipts,
        commands,
    ]
    for item in history.commands:
        queue.append([] if item.preparation is None else [document(item.preparation)])
        event = item.pending_event
        queue.append(
            []
            if event is None
            else [
                {
                    **document(event),
                    "event_id": event.event_id,
                    "command_id": event.command_id,
                    "run_id": event.state.run_id,
                    "incident_id": event.state.incident_id,
                    "state_version": event.state.state_version,
                }
            ]
        )
        queue.append(
            []
            if item.outcome is None
            else [{"receipt_id": item.request.command_id, "disposition": item.outcome.disposition}]
        )
    return queue


class ScriptedReadConnection:
    """No database: checks query/read orchestration only, not SQL behavior."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.queries = []

    async def execute(self, query):
        from sqlalchemy.sql import Select

        assert isinstance(query, Select), "history extraction must not issue mutations"
        self.queries.append(query)
        return Rows(self.rows.pop(0))


class ScriptedHistoryOwner:
    _engine = object()

    def __init__(self, history):
        self.history = history
        self.connections = []

    async def _owned_request(self, connection, original):
        self.connections.append(connection)
        assert original == self.history.commands[0].request

    async def _outcome(self, connection, command_id):
        self.connections.append(connection)
        assert command_id == self.history.commands[0].request.command_id
        return self.history.commands[0].outcome


@pytest.mark.parametrize("prefix", [False, True])
async def test_read_boundary_is_detached_and_uses_one_connection(monkeypatch, prefix):
    from contextlib import asynccontextmanager

    from incident_platform.persistence import terminal_history as module

    history = await synthetic_history(prefix)
    owner = ScriptedHistoryOwner(history)
    connection = ScriptedReadConnection(read_rows(history))
    closed = []

    @asynccontextmanager
    async def transaction(engine):
        assert engine is owner._engine
        try:
            yield connection
        finally:
            closed.append(True)

    monkeypatch.setattr(module, "read_transaction", transaction)
    result = await module.read_terminal_history(
        owner, history.states[0].run_id, history.states[0].incident_id
    )
    assert result == history and result is not history and closed == [True]
    assert owner.connections == [connection, connection] and connection.rows == []
    # The returned detached state cannot change the original fixture/store view.
    object.__setattr__(result.states[0], "hypotheses", ())
    assert history.states[0].hypotheses


@pytest.mark.parametrize(
    "mutation",
    [
        "unregistered",
        "head",
        "missing_delta",
        "origin",
        "delta_index",
        "state_index",
        "checksum",
        "command_index",
        "event_index",
        "receipt_index",
        "missing_preparation",
        "missing_event",
    ],
)
async def test_read_boundary_rejects_index_and_inventory_corruption(mutation):
    from incident_platform.persistence.terminal_history import _read_on

    history = await synthetic_history()
    rows = read_rows(history)
    if mutation == "unregistered":
        rows[0] = []
    elif mutation == "head":
        rows[0][0]["state_version"] = 3
    elif mutation == "missing_delta":
        rows[2] = []
    elif mutation == "origin":
        rows[1][1]["producing_delta_id"] = "other"
    elif mutation == "delta_index":
        rows[2][0]["delta_id"] = "other"
    elif mutation == "state_index":
        rows[1][1]["state_hash"] = "a" * 64
    elif mutation == "checksum":
        rows[2][0]["storage_sha256"] = "a" * 64
    elif mutation == "command_index":
        rows[4][0]["command_id"] = "other"
    elif mutation == "event_index":
        rows[6][0]["event_id"] = "other"
    elif mutation == "receipt_index":
        rows[7][0]["receipt_id"] = "other"
    elif mutation == "missing_preparation":
        rows[5] = []
    elif mutation == "missing_event":
        rows[6] = []
    with pytest.raises(PersistenceError):
        result = await _read_on(
            ScriptedHistoryOwner(history),
            ScriptedReadConnection(rows),
            history.states[0].run_id,
            history.states[0].incident_id,
        )
        inspect_terminal_history(result)


async def synthetic_operator_history(monkeypatch, decision):
    from contextlib import asynccontextmanager

    from incident_platform.persistence import terminal_commands as module
    from incident_platform.persistence.terminal_records import (
        OperatorAuthorization,
        TerminalCommandRequest,
    )
    from incident_platform.state.terminal import TerminalState

    history = await synthetic_history(prefix=True)
    current = history.states[-1]
    assert isinstance(current, TerminalState)
    original = history.commands[0].request
    operator = TerminalCommandRequest(
        schema_id="terminal_command_request",
        schema_version="1.0.0",
        command_id="operator-command",
        delta_id="operator-delta",
        event_id="operator-event",
        service_id=original.service_id,
        reason="Synthetic offline audit, no authority claim.",
        intent={
            "kind": "operator",
            "before": bind_terminal_state(current),
            "decision": decision,
            "proposed_revision": original.intent.candidate if decision == "revise" else None,
        },
    )

    class SyntheticAuthorization:
        def authorize(self, value):
            return OperatorAuthorization(
                authorization_id="synthetic",
                actor_id="synthetic-operator",
                source_id="test",
                policy_version="r1",
                request_hash=_digest(_wire(value)),
            )

    @asynccontextmanager
    async def no_db(engine):
        yield object()

    async def current_state(connection, run_id, incident_id, *, lock):
        assert (run_id, incident_id) == (current.run_id, current.incident_id)
        return current

    monkeypatch.setattr(module, "read_transaction", no_db)
    monkeypatch.setattr(module, "_current", current_state)
    owner = service(operators=SyntheticAuthorization())
    created = "2026-10-25T08:00:00.000000Z"
    observation = await owner._prepare_operator(operator, created)
    after = apply_terminal_delta(current, observation.delta)
    outcome = TerminalCommandOutcome(
        schema_id="terminal_command_outcome",
        schema_version="1.0.0",
        command_id=operator.command_id,
        request_hash=_digest(_wire(operator)),
        disposition="committed",
        state=after,
        failure_code=None,
    )
    event = PendingTerminalEvent(
        schema_id="terminal_outbox_event",
        schema_version="1.0.0",
        event_id=operator.event_id,
        command_id=operator.command_id,
        state=bind_terminal_state(after),
        terminal_decision_id=after.terminal.decision_id,
        operator_audit=observation.delta.change.audit,
        delivery_status="pending",
    )
    item = TerminalCommandHistory(operator, created, observation, outcome, event)
    complete = replace(
        history,
        states=(*history.states, after),
        deltas=(*history.deltas, observation.delta),
        receipts=(
            *history.receipts,
            HistoryReceipt(
                operator.command_id,
                after.run_id,
                after.incident_id,
                after.state_version,
                operator.delta_id,
            ),
        ),
        commands=(*history.commands, item),
    )
    return complete


@pytest.mark.parametrize("decision", ["accept", "reject", "revise"])
async def test_offline_operator_audit_preserves_original_and_is_not_an_operator_grant(
    monkeypatch, decision
):
    complete = await synthetic_operator_history(monkeypatch, decision)
    after, current, item = complete.states[-1], complete.states[-2], complete.commands[-1]
    assert inspect_terminal_history(complete) == after
    assert after.terminal == current.terminal
    bad = replace(item, preparation=item.preparation.model_copy(update={"authorization": None}))
    with pytest.raises(PersistenceError, match="authorization"):
        inspect_terminal_history(replace(complete, commands=(*complete.commands[:-1], bad)))


@pytest.mark.parametrize(
    "field",
    [
        "reason",
        "actor_id",
        "authorization_id",
        "authorization_source",
        "authorization_policy_version",
        "decision",
        "created_at",
    ],
)
async def test_rehashed_operator_history_cannot_change_original_command_meaning(monkeypatch, field):
    complete = await synthetic_operator_history(monkeypatch, "accept")
    item, delta = complete.commands[-1], complete.deltas[-1]
    original_request = _wire(item.request)
    original_delta = _wire(delta)
    replacement = {"decision": "reject", "created_at": "2026-10-25T09:00:00.000000Z"}.get(
        field, "altered"
    )
    audit = delta.change.audit.model_copy(update={field: replacement})
    updates = {"change": delta.change.model_copy(update={"audit": audit})}
    if field == "actor_id":
        updates["actor"] = delta.actor.model_copy(update={"actor_id": replacement})
    if field == "created_at":
        updates["created_at"] = replacement
    changed = delta.model_copy(update=updates)
    after = apply_terminal_delta(complete.states[-2], changed)
    altered_item = replace(
        item,
        preparation=item.preparation.model_copy(update={"delta": changed}),
        outcome=item.outcome.model_copy(update={"state": after}),
        pending_event=item.pending_event.model_copy(
            update={
                "state": bind_terminal_state(after),
                "operator_audit": audit,
            }
        ),
    )
    altered = replace(
        complete,
        states=(*complete.states[:-1], after),
        deltas=(*complete.deltas[:-1], changed),
        commands=(*complete.commands[:-1], altered_item),
    )
    assert altered_item.request == item.request
    assert altered_item.outcome.request_hash == item.outcome.request_hash
    assert changed.cause == delta.cause
    with pytest.raises(PersistenceError):
        inspect_terminal_history(altered)
    assert _wire(item.request) == original_request and _wire(delta) == original_delta
    assert inspect_terminal_history(complete) == complete.states[-1]


async def test_cancelled_read_releases_boundary_without_returning_partial_history(monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager

    from incident_platform.persistence import terminal_history as module

    closed = []

    class CancelledRead:
        async def execute(self, query):
            raise asyncio.CancelledError()

    @asynccontextmanager
    async def transaction(engine):
        try:
            yield CancelledRead()
        finally:
            closed.append(True)

    monkeypatch.setattr(module, "read_transaction", transaction)
    owner = ScriptedHistoryOwner(await synthetic_history())
    with pytest.raises(asyncio.CancelledError):
        await module.read_terminal_history(owner, "run", "incident")
    assert closed == [True] and owner.connections == []


async def test_diagnostic_set_permutation_uses_unchanged_terminal_canonical_contract():
    history = await synthetic_history(uncertain=True)
    item = history.commands[0]
    delta = item.preparation.delta
    identifiers = delta.change.decision.unverified_claim_ids
    assert len(identifiers) > 1
    reordered = delta.model_copy(
        update={
            "change": delta.change.model_copy(
                update={
                    "decision": delta.change.decision.model_copy(
                        update={"unverified_claim_ids": tuple(reversed(identifiers))}
                    ),
                }
            )
        }
    )
    item = replace(item, preparation=item.preparation.model_copy(update={"delta": reordered}))
    assert inspect_terminal_history(replace(history, commands=(item,))) == history.states[-1]


@pytest.mark.parametrize("kind", [None, "failed", "cancelled", "not_terminal"])
async def test_read_boundary_preserves_absent_and_noncommitted_outcomes(kind):
    from incident_platform.persistence.terminal_history import _read_on

    history = await synthetic_history()
    item = history.commands[0]
    outcome = (
        None
        if kind is None
        else item.outcome.model_copy(
            update={
                "disposition": kind,
                "state": None,
                "failure_code": "SAFE_FAILURE" if kind in {"failed", "cancelled"} else None,
            }
        )
    )
    history = replace(
        history,
        states=history.states[:1],
        deltas=(),
        receipts=(),
        commands=(
            replace(
                item,
                preparation=nonterminal_preparation(item) if kind == "not_terminal" else None,
                outcome=outcome,
                pending_event=None,
            ),
        ),
    )
    rows = read_rows(history)
    if kind is not None:
        rows[7][0]["receipt_id"] = None
    connection = ScriptedReadConnection(rows)
    result = await _read_on(
        ScriptedHistoryOwner(history),
        connection,
        history.states[0].run_id,
        history.states[0].incident_id,
    )
    assert result == history and connection.rows == []
    assert inspect_terminal_history(result) == history.states[0]


async def test_nonterminal_history_fixture_passes_schema_but_fails_source_validation():
    from test_common_output3 import Assessor

    from incident_platform.persistence.terminal_records import TerminalCommandRequest

    value = fixture()
    original = request(value)
    invalid_shape = original.model_dump(mode="json")
    invalid_shape["intent"]["candidate"]["proposed_actions"][0]["sop_refs"] = []
    with pytest.raises(ValidationError, match="at least 1 item"):
        TerminalCommandRequest.model_validate(invalid_shape)
    document = original.model_dump(mode="json")
    document["intent"]["candidate"]["proposed_actions"][0]["sop_refs"][0]["step_ref"]["step_id"] = (
        "unregistered-step"
    )
    typed = TerminalCommandRequest.model_validate(document)
    from full_output_fixtures import CurrentEvaluations

    from incident_platform.persistence.terminal_sources import LoadedTerminalSources

    loaded = LoadedTerminalSources(
        parse_incident_state(value.state), value.sources, CurrentEvaluations(value), None
    )
    with pytest.raises(PersistenceError) as rejected:
        loaded.material(typed)
    assert rejected.value.code == "TERMINAL_SOURCE_REJECTED"
    # The bare acceptance service can report rejection; the owned command's
    # earlier material gate instead retains a failed preparation outcome.
    judge = Assessor()
    result = await prepare_output2_terminal(
        typed.intent.candidate,
        parse_incident_state(value.state),
        typed.intent.context,
        binding=full_binding(value, judge),
        assessment_id=typed.command_id,
        decision_id=typed.command_id,
        reason=typed.reason,
    )
    assert result.result.outcome == "rejected"
    assert {violation.code for violation in result.result.violations} == {
        "UNVERIFIED_SOP_REFERENCE"
    }
    assert result.decision is result.assessment is None and judge.calls == 0
    assert (
        original.intent.candidate.proposed_actions[0].sop_refs[0].step_ref.step_id
        != "unregistered-step"
    )


async def test_valid_nonterminal_fixture_passes_owned_material_and_preparation_gates():
    from full_output_fixtures import CurrentEvaluations
    from sop_engine_fixtures import evidence
    from test_common_output3 import Assessor

    from incident_platform.persistence.terminal_sources import LoadedTerminalSources

    value = fixture(records=[evidence({})])
    original = request(value)
    state = parse_incident_state(value.state)
    loaded = LoadedTerminalSources(state, value.sources, CurrentEvaluations(value), None)
    material = loaded.material(original)
    judge = Assessor()
    proposal = await prepare_output2_terminal(
        original.intent.candidate,
        state,
        original.intent.context,
        binding=full_binding(value, judge),
        assessment_id=original.command_id,
        decision_id=original.command_id,
        reason=original.reason,
    )
    prepared = service(value)._prepared_acceptance(
        original,
        "2026-10-25T07:00:00.000000Z",
        proposal,
        material,
    )
    assert state.state_version == 0 and original.intent.candidate.mandatory_missing_information
    assert prepared.acceptance.outcome == "information_required" and judge.calls == 1
    assert prepared.delta is prepared.assessment is None
    assert prepared.source_material == material.decode()
