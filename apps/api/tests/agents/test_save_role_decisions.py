"""Role completion checks connect saved steps and requests in memory."""


import pytest
from pydantic import ValidationError
from test_role_history_store import Observations, installed

from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.decisions.role_decision_commands import RoleDecisionCommandStore
from incident_platform.persistence.decisions.role_decision_records import (
    StateRoleFinishRequest,
    selected_completion,
    source_request,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.state.finish_incident import apply_incident_decision_change


def selection(history):
    return StateRoleFinishRequest(
        schema_id="state_role_finish_request",
        service_id=history.execution.service_id,
        execution_id=history.execution.execution_id,
        completion_sequence=len(history.events) - 1,
        completion_hash=history.last_hash,
    )


async def completed(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    value.context_update(counts={"agent_call_count": 1, "retrieval_count": 0, "replan_count": 0})
    await producer.accept(
        "sample-execution",
        value.context,
        source_receipt_ids=("sample-source",),
        recorder=Observations(),
    )
    return producer, storage.history, value, adapter


async def test_original_acceptance_preparation_keeps_prefix_and_verifier_tail(monkeypatch):
    from incident_platform.state.loader import parse_incident_state

    producer, history, value, adapter = await completed(monkeypatch)
    request = selection(history)
    selected_completion(history, request)
    service = RoleDecisionCommandStore(producer, clock=lambda: "2025-01-01T00:00:00.000Z")
    decision_request = source_request(history)
    prepared = service._preparation(history, decision_request, "2025-01-01T00:00:00.000Z")
    assert prepared.assessment == history.completed.assessment
    assert prepared.acceptance == history.completed.acceptance
    assert prepared.delta.change.decision == history.completed.decision
    assert prepared.assessment.observation.context.counts.agent_call_count == 1
    assert history.completed.final_provider_calls == len(adapter.received) == 2
    result = apply_incident_decision_change(parse_incident_state(value.state), prepared.delta)
    assert result.active_basis == history.execution.basis
    assert result.state_version == history.execution.basis.state_version + 1
    assert len(adapter.received) == 2
    # The separate capability must not widen the old installed in-process API.
    with pytest.raises(PersistenceError, match="installed policy"):
        service._commands._request(decision_request)


@pytest.mark.parametrize(
    "field,value",
    [
        ("service_id", "different_service"),
        ("execution_id", "another-execution"),
        ("completion_sequence", 0),
    ],
)
async def test_exact_completion_selector_rejects_substitution(monkeypatch, field, value):
    _, history, _, adapter = await completed(monkeypatch)
    request = selection(history).model_copy(update={field: value})
    with pytest.raises(PersistenceError, match="original completed run record"):
        selected_completion(history, request)
    assert len(adapter.received) == 2


async def test_no_caller_acceptance_or_future_capability(monkeypatch):
    _, history, _, _ = await completed(monkeypatch)
    document = selection(history).model_dump(mode="json")
    for update in ({"accepted": True}, {"schema_version": "unexpected_format"}, {"capability": "full-episode"}):
        with pytest.raises(ValidationError):
            StateRoleFinishRequest.model_validate({**document, **update})


async def test_decision_step_rejects_a_workflow_that_has_not_finished(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch)
    await producer.invoke("sample-execution", "planning")
    with pytest.raises(PersistenceError, match="original completed run record"):
        selected_completion(storage.history, selection(storage.history))
    with pytest.raises(PersistenceError, match="unavailable"):
        source_request(storage.history)
    assert len(adapter.received) == 1


async def staged_case(monkeypatch):
    """In-memory SQL rows for staging, reservation, setup and completion."""
    from contextlib import asynccontextmanager
    from copy import deepcopy
    from types import SimpleNamespace

    from output_test_data import CurrentEvaluations
    from sqlalchemy.sql.dml import Insert

    from incident_platform.persistence.decisions import final_decision_commands as shared
    from incident_platform.persistence.decisions import role_decision_commands as module
    from incident_platform.persistence.decisions.final_decision_sources import LoadedDecisionSources
    from incident_platform.state.loader import parse_incident_state

    producer, history, value, adapter = await completed(monkeypatch)
    service = RoleDecisionCommandStore(producer, clock=lambda: "2025-01-01T00:00:00.000Z")
    state = parse_incident_state(value.state)
    storage = SimpleNamespace(rows={}, commits=0, rollbacks=0, loads=0)

    class Result:
        def __init__(self, row):
            self.row = row

        def mappings(self):
            return self

        def one_or_none(self):
            return self.row

        def first(self):
            return self.row

    class SyncConnection:
        def execute(self, statement):
            table = statement.get_final_froms()[0].name
            return Result(storage.rows.get(table))

    class Connection:
        async def execute(self, statement):
            if isinstance(statement, Insert):
                table = statement.table.name
                assert table not in storage.rows
                storage.rows[table] = statement.compile().params
                return Result(None)
            return SyncConnection().execute(statement)

        async def run_sync(self, callback, *args):
            return callback(SyncConnection(), *args)

    @asynccontextmanager
    async def transaction(engine):
        before = deepcopy(storage.rows)
        try:
            yield Connection()
        except BaseException:
            storage.rows = before
            storage.rollbacks += 1
            raise
        else:
            storage.commits += 1

    async def load(connection, execution_id, *, lock):
        assert execution_id == history.execution.execution_id
        return history

    def load_on(connection, execution_id):
        assert execution_id == history.execution.execution_id
        return history

    async def current(*args, **kwargs):
        return state

    async def sources(*args):
        storage.loads += 1
        return LoadedDecisionSources(state, value.sources, CurrentEvaluations(value), None)

    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "read_transaction", transaction)
    monkeypatch.setattr(module, "load_decision_sources", sources)
    monkeypatch.setattr(shared, "_current", current)
    monkeypatch.setattr(producer._history_store, "_load", load)
    monkeypatch.setattr(producer._history_store, "load_on", load_on)
    return service, selection(history), history, storage, adapter, sources


async def test_second_decision_preparation_reuses_saved_completion(monkeypatch):
    service, request, history, storage, adapter, _ = await staged_case(monkeypatch)
    first = await service._stage(request)
    assert first == (source_request(history), None)
    assert set(storage.rows) == {
        "decision_commands",
        "decision_preparations",
        "role_completion_intents",
    }
    assert storage.loads == 2 and storage.commits == 1
    assert await service._stage(request) == first
    assert storage.loads == 2 and len(adapter.received) == 2
    assert await service.outcome(request) is None


@pytest.mark.parametrize("when", [1, 2])
async def test_late_source_installation_drift_rolls_back_intent_and_preparation(monkeypatch, when):
    from incident_platform.persistence.decisions import role_decision_commands as module

    service, request, _, storage, adapter, original = await staged_case(monkeypatch)

    async def changed(*args):
        loaded = await original(*args)
        if storage.loads == when:
            object.__setattr__(service._producer._history_store.profile, "profile_id", "changed")
        return loaded

    monkeypatch.setattr(module, "load_decision_sources", changed)
    with pytest.raises(PersistenceError, match="configured roles or model adapter changed"):
        await service._stage(request)
    assert storage.rows == {} and storage.rollbacks == 1 and storage.commits == 0
    assert len(adapter.received) == 2


async def test_preexisting_other_command_is_not_adopted(monkeypatch):
    service, request, _, storage, adapter, _ = await staged_case(monkeypatch)
    storage.rows["decision_commands"] = {"command_id": request.execution_id}
    with pytest.raises(PersistenceError, match="identity already belongs to another command"):
        await service._stage(request)
    assert set(storage.rows) == {"decision_commands"}
    assert storage.loads == 0 and len(adapter.received) == 2


async def test_preparation_drift_cannot_recover_as_original_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions.final_decision_commands import _document, _wire
    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandPreparation,
    )

    service, request, _, storage, adapter, _ = await staged_case(monkeypatch)
    await service._stage(request)
    row = storage.rows["decision_preparations"]
    prepared = _document(row, DecisionCommandPreparation)
    altered = prepared.model_copy(update={"source_material": "another material"})
    raw = _wire(altered)
    row.update(document=raw, storage_sha256=hash_bytes(raw))
    with pytest.raises(PersistenceError, match="saved preparation is missing or differs"):
        await service._stage(request)
    assert len(adapter.received) == 2


@pytest.mark.parametrize("kind", ["cancel", "source_drift", "material_drift"])
async def test_source_failure_rolls_back_all_admission_rows(monkeypatch, kind):
    import asyncio

    from incident_platform.persistence.decisions import role_decision_commands as module

    service, request, _, storage, adapter, original = await staged_case(monkeypatch)

    async def changed(*args):
        loaded = await original(*args)
        if kind == "cancel":
            raise asyncio.CancelledError()
        if kind == "source_drift":
            from types import SimpleNamespace

            return SimpleNamespace(material=lambda request: b"changed")
        from types import SimpleNamespace

        def material(request):
            result = loaded.material(request)
            object.__setattr__(service._producer._history_store.profile, "profile_id", "changed")
            return result

        return SimpleNamespace(material=material)

    monkeypatch.setattr(module, "load_decision_sources", changed)
    with pytest.raises(asyncio.CancelledError if kind == "cancel" else PersistenceError):
        await service._stage(request)
    assert not storage.rows and storage.rollbacks == 1
    assert len(adapter.received) == 2


async def test_submit_uses_one_existing_preparation_not_verifier(monkeypatch):
    from types import SimpleNamespace

    service, request, history, storage, adapter, _ = await staged_case(monkeypatch)
    expected = SimpleNamespace(disposition=DECISION_COMMITTED)
    called = []

    async def finish(decision_request):
        called.append(decision_request)
        assert set(storage.rows) == {
            "decision_commands",
            "decision_preparations",
            "role_completion_intents",
        }
        return expected

    monkeypatch.setattr(service._commands, "_finish", finish)
    assert await service.submit(request) is expected
    assert called == [source_request(history)]
    assert len(adapter.received) == 2


async def test_completion_requires_a_saved_intent_and_matching_effective_request(monkeypatch):
    from types import SimpleNamespace

    service, request, history, storage, _, _ = await staged_case(monkeypatch)

    class Result:
        def mappings(self):
            return self

        def one_or_none(self):
            return storage.rows.get("role_completion_intents")

    connection = SimpleNamespace(execute=lambda statement: Result())
    decision_request = source_request(history)
    with pytest.raises(PersistenceError, match="saved request to finish this role is required"):
        service._completion_check.verify_on(connection, decision_request)
    await service._stage(request)
    service._completion_check.verify_on(connection, decision_request)
    changed = decision_request.model_copy(update={"reason": "different original decision"})
    with pytest.raises(PersistenceError, match="original saved role completion"):
        service._completion_check.verify_on(connection, changed)


@pytest.mark.parametrize(
    "fault", [None, "engine", "transaction", "missing", "header_index", "event_index"]
)
async def test_role_history_reader_uses_rows_in_the_same_transaction(monkeypatch, fault):
    from types import SimpleNamespace

    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.common.json_bytes import write_model_json
    from incident_platform.persistence.roles.role_history_store import RoleHistoryStore

    _producer, history, _, _ = await completed(monkeypatch)
    engine = SimpleNamespace(sync_engine=object())
    role_store = RoleHistoryStore(
        engine, service_id=history.execution.service_id, profile=history.execution.profile
    )
    header = history.execution
    raw = write_model_json(header)
    row = {
        "execution_id": header.execution_id,
        "run_id": header.basis.run_id,
        "incident_id": header.basis.incident_id,
        "state_version": header.basis.state_version,
        "document": raw,
        "storage_sha256": hash_bytes(raw),
    }
    events = []
    for event in history.events:
        raw = write_model_json(event)
        events.append(
            {
                "execution_id": event.execution_id,
                "sequence": event.sequence,
                "document": raw,
                "storage_sha256": hash_bytes(raw),
            }
        )
    if fault == "header_index":
        row["state_version"] += 1
    if fault == "event_index":
        events[-1]["sequence"] += 1

    class Result:
        def mappings(self):
            return self

        def one_or_none(self):
            return None if fault == "missing" else row

        def all(self):
            return events

    connection = SimpleNamespace(
        engine=object() if fault == "engine" else engine.sync_engine,
        in_transaction=lambda: fault != "transaction",
        execute=lambda statement: Result(),
    )
    if fault is None:
        actual = role_store.load_on(connection, header.execution_id)
        assert actual == history
    else:
        with pytest.raises(ValueError if fault in {"engine", "transaction"} else PersistenceError):
            role_store.load_on(connection, header.execution_id)


async def test_missing_outcome_or_rejected_request_leaves_command_unsaved(monkeypatch):
    service, request, _, storage, adapter, _ = await staged_case(monkeypatch)
    assert await service.outcome(request) is None
    with pytest.raises(PersistenceError, match="different decision service"):
        await service.submit(request.model_copy(update={"service_id": "other"}))
    assert not storage.rows and len(adapter.received) == 2


async def test_repeated_intent_exact_hash_is_not_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.persistence.decisions.final_decision_commands import _wire

    service, request, _, storage, adapter, _ = await staged_case(monkeypatch)
    await service._stage(request)
    wrong = request.model_copy(update={"service_id": "different"})
    raw = _wire(wrong)
    storage.rows["role_completion_intents"].update(document=raw, storage_sha256=hash_bytes(raw))
    with pytest.raises(PersistenceError, match="saved completed role result"):
        await service._stage(request)
    assert len(adapter.received) == 2
