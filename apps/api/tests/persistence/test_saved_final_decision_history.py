"""Check the shape and links of saved decisions."""

from dataclasses import replace

import pytest
from incident_state_test_data import fire_history, initial_state
from output_test_data import make_test_output
from pydantic import ValidationError
from test_final_decision_checks import request, service
from test_final_incident_state import full_binding

from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.contracts.reply_check_codes import UNVERIFIED_SOP_REFERENCE
from incident_platform.output.final_decision import prepare_decision_with_state_review
from incident_platform.persistence.decisions.final_decision_commands import _digest, _wire
from incident_platform.persistence.decisions.final_decision_history import (
    DecisionCommandHistory,
    DecisionHistory,
    HistoryReceipt,
    inspect_decision_history,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_REVIEW_CANCELLED,
    DECISION_REVIEW_FAILED,
    CommandAcceptance,
    DecisionCommandOutcome,
    DecisionEventToSend,
)
from incident_platform.persistence.errors import DECISION_SOURCE_REJECTED, PersistenceError
from incident_platform.state.final_state import bind_incident_decision_state
from incident_platform.state.finish_incident import apply_incident_decision_change
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.transition import apply_state_delta


async def synthetic_history(prefix=False, uncertain=False):
    value = make_test_output()
    initial = parse_incident_state(value.state)
    active_delta = None
    if prefix:
        from state_storage_test_data import counter_delta

        active_delta = counter_delta(0, run_id=initial.run_id, incident_id=initial.incident_id)
        active = apply_state_delta(initial, active_delta)
        value = make_test_output(state=active.model_dump(mode="json"))
    original = request(value)
    decision_service = service(value)
    state = parse_incident_state(value.state)
    from test_shared_output_acceptance import Assessor

    prepared = await prepare_decision_with_state_review(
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
    observation = decision_service._observed_preparation(
        original,
        created,
        assessment,
        acceptance,
        prepared.decision,
        b'{"synthetic_only":true}',
    )
    delta = observation.delta
    assert delta is not None
    decision_state = apply_incident_decision_change(state, delta)
    outcome = DecisionCommandOutcome(
        schema_id="decision_result",
        command_id=original.command_id,
        request_hash=_digest(_wire(original)),
        disposition=DECISION_COMMITTED,
        state=decision_state,
        failure_code=None,
    )
    event = DecisionEventToSend(
        schema_id="decision_event",
        event_id=original.event_id,
        command_id=original.command_id,
        state=bind_incident_decision_state(decision_state),
        decision_id=decision_state.final_decision.decision_id,
        operator_audit=None,
        delivery_status="waiting_for_delivery",
    )
    decision_receipt = HistoryReceipt(
        original.command_id, state.run_id, state.incident_id, decision_state.state_version, delta.delta_id
    )
    return DecisionHistory(
        (state, decision_state) if active_delta is None else (initial, state, decision_state),
        (delta,) if active_delta is None else (active_delta, delta),
        (decision_receipt,)
        if active_delta is None
        else (
            HistoryReceipt(
                "active-receipt", initial.run_id, initial.incident_id, 1, active_delta.delta_id
            ),
            decision_receipt,
        ),
        (DecisionCommandHistory(original, created, observation, outcome, event),),
    )


async def test_history_inspection_reads_saved_state_without_commit_access():
    history = await synthetic_history()
    assert inspect_decision_history(history) == history.states[-1]
    assert inspect_decision_history(history) is not history.states[-1]
    assert history.commands[0].event_to_send.delivery_status == "waiting_for_delivery"
    assert not hasattr(history, "verified") and not hasattr(history, "resume")


def unfinished_preparation(item):
    return item.preparation.model_copy(
        update={
            "delta": None,
            "assessment": None,
            "acceptance": item.preparation.acceptance.model_copy(update={"outcome": "rejected"}),
        }
    )


@pytest.mark.parametrize("kind", [None, DECISION_REVIEW_FAILED, DECISION_REVIEW_CANCELLED, "not_finished"])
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
                "failure_code": "SAFE_FAILURE" if kind in {DECISION_REVIEW_FAILED, DECISION_REVIEW_CANCELLED} else None,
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
                event_to_send=None,
                preparation=unfinished_preparation(item)
                if kind == "not_finished"
                else item.preparation,
            ),
        ),
    )
    assert inspect_decision_history(active) == active.states[0]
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
async def test_missing_and_replaced_fields_are_rejected(mutation):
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
            item = replace(item, event_to_send=None)
        elif mutation == "wrong_event":
            item = replace(
                item, event_to_send=item.event_to_send.model_copy(update={"event_id": "foreign"})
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
        inspect_decision_history(history)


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
    history = DecisionHistory(tuple(states), deltas, receipts, ())
    assert inspect_decision_history(history) == states[-1]
    with pytest.raises(PersistenceError):
        inspect_decision_history(replace(history, states=(states[0], *reversed(states[1:]))))
    with pytest.raises(PersistenceError):
        inspect_decision_history(replace(history, deltas=tuple(reversed(deltas))))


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


def read_rows(history: DecisionHistory) -> list[list[dict[str, object]]]:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions.final_decision_commands import _binding
    from incident_platform.state.final_state import (
        IncidentDecisionState,
        decision_record_json_bytes,
    )
    from incident_platform.state.json_bytes import incident_state_json_bytes

    def document(value, raw=None):
        raw = raw if raw is not None else _wire(value)
        return {"document": raw, "storage_sha256": hash_bytes(raw)}

    versions = []
    for i, state in enumerate(history.states):
        raw = (
            decision_record_json_bytes(state)
            if isinstance(state, IncidentDecisionState)
            else incident_state_json_bytes(state)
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
        event = item.event_to_send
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


class ScriptedDecisionHistory:
    _engine = object()

    def __init__(self, history):
        self.history = history
        self.connections = []

    async def _load_reserved_request(self, connection, original):
        self.connections.append(connection)
        assert original == self.history.commands[0].request

    async def _outcome(self, connection, command_id):
        self.connections.append(connection)
        assert command_id == self.history.commands[0].request.command_id
        return self.history.commands[0].outcome


@pytest.mark.parametrize("prefix", [False, True])
async def test_history_read_returns_a_copy_and_uses_one_connection(monkeypatch, prefix):
    from contextlib import asynccontextmanager

    from incident_platform.persistence.decisions import final_decision_history as module

    history = await synthetic_history(prefix)
    decision_service = ScriptedDecisionHistory(history)
    connection = ScriptedReadConnection(read_rows(history))
    closed = []

    @asynccontextmanager
    async def transaction(engine):
        assert engine is decision_service._engine
        try:
            yield connection
        finally:
            closed.append(True)

    monkeypatch.setattr(module, "read_transaction", transaction)
    result = await module.read_decision_history(
        decision_service, history.states[0].run_id, history.states[0].incident_id
    )
    assert result == history and result is not history and closed == [True]
    assert decision_service.connections == [connection, connection] and connection.rows == []
    # The returned detached state cannot change the original make_test_output/store view.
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
async def test_history_read_rejects_corrupt_indexes_and_lists(mutation):
    from incident_platform.persistence.decisions.final_decision_history import _read_on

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
            ScriptedDecisionHistory(history),
            ScriptedReadConnection(rows),
            history.states[0].run_id,
            history.states[0].incident_id,
        )
        inspect_decision_history(result)


async def synthetic_operator_history(monkeypatch, decision):
    from contextlib import asynccontextmanager

    from incident_platform.persistence.decisions import final_decision_commands as module
    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandRequest,
        OperatorAuthorization,
    )
    from incident_platform.state.final_state import IncidentDecisionState

    history = await synthetic_history(prefix=True)
    current = history.states[-1]
    assert isinstance(current, IncidentDecisionState)
    original = history.commands[0].request
    operator = DecisionCommandRequest(
        schema_id="decision_request",
        command_id="operator-command",
        delta_id="operator-delta",
        event_id="operator-event",
        service_id=original.service_id,
        reason="Sample audit without an operator grant.",
        intent={
            "kind": "operator",
            "before": bind_incident_decision_state(current),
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
                policy_version="allow_operator_review",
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
    decision_service = service(operators=SyntheticAuthorization())
    created = "2026-10-25T08:00:00.000000Z"
    observation = await decision_service._prepare_operator(operator, created)
    after = apply_incident_decision_change(current, observation.delta)
    outcome = DecisionCommandOutcome(
        schema_id="decision_result",
        command_id=operator.command_id,
        request_hash=_digest(_wire(operator)),
        disposition=DECISION_COMMITTED,
        state=after,
        failure_code=None,
    )
    event = DecisionEventToSend(
        schema_id="decision_event",
        event_id=operator.event_id,
        command_id=operator.command_id,
        state=bind_incident_decision_state(after),
        decision_id=after.final_decision.decision_id,
        operator_audit=observation.delta.change.audit,
        delivery_status="waiting_for_delivery",
    )
    item = DecisionCommandHistory(operator, created, observation, outcome, event)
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
async def test_reading_operator_audit_keeps_record_without_granting_access(
    monkeypatch, decision
):
    complete = await synthetic_operator_history(monkeypatch, decision)
    after, current, item = complete.states[-1], complete.states[-2], complete.commands[-1]
    assert inspect_decision_history(complete) == after
    assert after.final_decision == current.final_decision
    bad = replace(item, preparation=item.preparation.model_copy(update={"authorization": None}))
    with pytest.raises(PersistenceError, match="authorization"):
        inspect_decision_history(replace(complete, commands=(*complete.commands[:-1], bad)))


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
    after = apply_incident_decision_change(complete.states[-2], changed)
    altered_item = replace(
        item,
        preparation=item.preparation.model_copy(update={"delta": changed}),
        outcome=item.outcome.model_copy(update={"state": after}),
        event_to_send=item.event_to_send.model_copy(
            update={
                "state": bind_incident_decision_state(after),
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
        inspect_decision_history(altered)
    assert _wire(item.request) == original_request and _wire(delta) == original_delta
    assert inspect_decision_history(complete) == complete.states[-1]


async def test_cancelled_history_read_releases_connection(monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager

    from incident_platform.persistence.decisions import final_decision_history as module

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
    decision_service = ScriptedDecisionHistory(await synthetic_history())
    with pytest.raises(asyncio.CancelledError):
        await module.read_decision_history(decision_service, "run", "incident")
    assert closed == [True] and decision_service.connections == []


async def test_decision_history_stays_valid_after_reordering_a_issue_set():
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
    assert inspect_decision_history(replace(history, commands=(item,))) == history.states[-1]


@pytest.mark.parametrize("kind", [None, DECISION_REVIEW_FAILED, DECISION_REVIEW_CANCELLED, "not_finished"])
async def test_history_read_keeps_missing_and_unfinished_results(kind):
    from incident_platform.persistence.decisions.final_decision_history import _read_on

    history = await synthetic_history()
    item = history.commands[0]
    outcome = (
        None
        if kind is None
        else item.outcome.model_copy(
            update={
                "disposition": kind,
                "state": None,
                "failure_code": "SAFE_FAILURE" if kind in {DECISION_REVIEW_FAILED, DECISION_REVIEW_CANCELLED} else None,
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
                preparation=unfinished_preparation(item) if kind == "not_finished" else None,
                outcome=outcome,
                event_to_send=None,
            ),
        ),
    )
    rows = read_rows(history)
    if kind is not None:
        rows[7][0]["receipt_id"] = None
    connection = ScriptedReadConnection(rows)
    result = await _read_on(
        ScriptedDecisionHistory(history),
        connection,
        history.states[0].run_id,
        history.states[0].incident_id,
    )
    assert result == history and connection.rows == []
    assert inspect_decision_history(result) == history.states[0]


async def test_decision_history_rejects_an_unverified_sop_reference_after_parsing():
    from test_shared_output_acceptance import Assessor

    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandRequest,
    )

    value = make_test_output()
    original = request(value)
    invalid_shape = original.model_dump(mode="json")
    invalid_shape["intent"]["candidate"]["proposed_actions"][0]["sop_refs"] = []
    with pytest.raises(ValidationError, match="at least 1 item"):
        DecisionCommandRequest.model_validate(invalid_shape)
    document = original.model_dump(mode="json")
    document["intent"]["candidate"]["proposed_actions"][0]["sop_refs"][0]["step_ref"]["step_id"] = (
        "unregistered-step"
    )
    typed = DecisionCommandRequest.model_validate(document)
    from output_test_data import CurrentEvaluations

    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources

    loaded = LoadedDecisionSources(
        parse_incident_state(value.state), value.sources, CurrentEvaluations(value), None
    )
    with pytest.raises(PersistenceError) as rejected:
        loaded.material(typed)
    assert rejected.value.code == DECISION_SOURCE_REJECTED
    # The acceptance service can report rejection. The saved command's
    # earlier material gate instead keeps a failed preparation outcome.
    judge = Assessor()
    result = await prepare_decision_with_state_review(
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
        UNVERIFIED_SOP_REFERENCE
    }
    assert result.decision is result.assessment is None and judge.calls == 0
    assert (
        original.intent.candidate.proposed_actions[0].sop_refs[0].step_ref.step_id
        != "unregistered-step"
    )


async def test_decision_preparation_asks_for_information_when_required_items_are_missing():
    from output_test_data import CurrentEvaluations
    from sop_evaluation_test_setup import evidence
    from test_shared_output_acceptance import Assessor

    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources

    value = make_test_output(records=[evidence({})])
    original = request(value)
    state = parse_incident_state(value.state)
    loaded = LoadedDecisionSources(state, value.sources, CurrentEvaluations(value), None)
    material = loaded.material(original)
    judge = Assessor()
    proposal = await prepare_decision_with_state_review(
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
    assert prepared.acceptance.outcome == INFORMATION_REQUIRED and judge.calls == 1
    assert prepared.delta is prepared.assessment is None
    assert prepared.source_material == material.decode()
