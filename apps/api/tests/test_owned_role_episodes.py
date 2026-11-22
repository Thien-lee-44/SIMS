"""Actual scripted producer/command orchestration with explicit transactional unit doubles."""

import asyncio
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from itertools import count
from types import SimpleNamespace

import pytest
from full_output_fixtures import fixture
from test_fixed_workflow import proposal, response, state_session
from test_owned_role_execution import owned_profile

from incident_platform.inference.fake import FakeInferenceAdapter, FakeReply
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.role_episode_producer import OwnedRoleEpisodeProducer
from incident_platform.persistence.role_episode_records import EpisodeProfile
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.transition import StateTransitionError
from incident_platform.tools.source_material import SourceSelection


def episode_profile(value=None, **changes):
    value, old = owned_profile(value)
    profile = EpisodeProfile(
        schema_id="owned_role_episode_profile",
        schema_version="1.0.0",
        profile_id="synthetic-episode-profile",
        capability="fixed-nonterminal-response-commands-r1",
        counting_policy="role-episode-accounting-r1",
        source_delivery="owned-application-material-r1",
        proposal_counter_policy="service-owned-admission-only",
        model=old.model,
        settings=old.settings,
        limits=old.limits,
        timeout_ms=old.timeout_ms,
        resources=old.resources,
        role_execution=old.role_execution,
        bounds=old.acceptance.policy,
    )
    return value, profile.model_copy(update=changes)


def hypothesis(value, identity="new-hypothesis"):
    item = proposal(
        value,
        {
            "op": "add_hypothesis",
            "hypothesis": {
                "hypothesis_id": identity,
                "statement": "Synthetic unresolved interpretation.",
                "assessment": "unknown",
                "evidence_refs": [],
            },
        },
    )
    return item.model_copy(
        update={"delta": item.delta.model_copy(update={"delta_id": "delta-" + identity})}
    )


async def installed(monkeypatch, replies=None, *, profile=None):
    from sqlalchemy.sql.dml import Insert, Update

    from incident_platform.persistence import role_episode_producer as producer_module
    from incident_platform.persistence import role_episode_store as module
    from incident_platform.persistence.records import StateCommitReceipt

    value, default = episode_profile()
    profile = profile or default
    adapter = FakeInferenceAdapter(
        replies or [FakeReply(completion_text=json.dumps(response(0, value)))]
    )
    sequence = count()
    source = SimpleNamespace(
        engine=SimpleNamespace(dialect=SimpleNamespace(name="postgresql", driver="asyncpg"), sync_engine=object())
    )
    producer = OwnedRoleEpisodeProducer(
        source,
        owner_id="episode-owner",
        profile=profile,
        adapter=adapter,
        new_call_id=lambda: "call-" + str(next(sequence)),
        clock=lambda: "2026-01-01T00:00:00.000000Z",
    )
    storage = SimpleNamespace(
        rows={},
        receipts={},
        state=parse_incident_state(value.state),
        commits=0,
        rollbacks=0,
        inside=False,
        lost=False,
    )

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def mappings(self):
            return self

        def one_or_none(self):
            assert len(self.rows) <= 1
            return self.rows[0] if self.rows else None

        def all(self):
            return self.rows

        def one(self):
            assert len(self.rows) == 1
            return self.rows[0]

        def first(self):
            return self.rows[0] if self.rows else None

    def execute_statement(statement):
        if isinstance(statement, Insert):
            table = statement.table.name
            row = statement.compile().params
            storage.rows.setdefault(table, []).append(row)
            return Result([])
        if isinstance(statement, Update):
            from incident_platform.state.terminal import load_terminal_delta
            from incident_platform.state.terminal_transition import apply_terminal_delta
            assert statement.table.name == "incident_heads"
            delta = load_terminal_delta(storage.rows["state_deltas"][-1]["document"])
            if storage.state.state_version != delta.from_state_version:
                return SimpleNamespace(rowcount=0)
            storage.state = apply_terminal_delta(storage.state, delta)
            return SimpleNamespace(rowcount=1)
        table = statement.get_final_froms()[0].name
        rows = storage.rows.get(table, [])
        if table == "state_versions":
            from incident_platform.persistence.records import document_bytes, storage_digest
            from incident_platform.state.transition import apply_state_delta
            current = parse_incident_state(value.state)
            active = [current]
            for receipt in storage.receipts.values():
                current = apply_state_delta(current, receipt.delta)
                active.append(current)
            rows = [*rows, *({"run_id": state.run_id, "incident_id": state.incident_id,
                "state_version": state.state_version, "state_hash": bind_incident_state(state).state_hash.value,
                "document": document_bytes(state), "storage_sha256": storage_digest(document_bytes(state))}
                for state in active)]
            expected = statement.compile().params["state_version_1"]
            rows = [row for row in rows if row["state_version"] == expected]
        return Result(rows)

    class SyncConnection:
        engine = source.engine.sync_engine

        def in_transaction(self):
            return storage.inside

        def execute(self, statement):
            return execute_statement(statement)

    class Connection:
        engine = source.engine

        def in_transaction(self):
            return storage.inside

        async def execute(self, statement):
            return execute_statement(statement)

        async def run_sync(self, function, *args):
            return function(SyncConnection(), *args)

    @asynccontextmanager
    async def transaction(engine):
        assert not storage.inside
        previous = deepcopy((storage.rows, storage.receipts, storage.state))
        storage.inside = True
        try:
            yield Connection()
        except BaseException:
            storage.rows, storage.receipts, storage.state = previous
            storage.rollbacks += 1
            raise
        else:
            storage.commits += 1
            if storage.lost:
                storage.lost = False
                raise CommitOutcomeUnknown()
        finally:
            storage.inside = False

    async def current(*args, **kwargs):
        return storage.state

    async def commit(connection, before, delta, receipt_id, transition, audit_matches):
        assert before == bind_incident_state(storage.state)
        assert receipt_id not in storage.receipts
        after, _artifact = await transition(connection, storage.state)
        receipt = StateCommitReceipt(receipt_id, before, bind_incident_state(after), delta)
        storage.receipts[receipt_id] = receipt
        storage.state = after
        return receipt

    async def receipt(connection, identity):
        return storage.receipts.get(identity)

    async def session(connection, state, ids, *, position="current"):
        assert not ids  # Sourceful definitions use the real PostgreSQL ledger below.
        local = deepcopy(value)
        local.state = state.model_dump(mode="json")
        selected = SourceSelection(
            schema_id="state_source_selection",
            schema_version="1.0.0",
            state=bind_incident_state(state),
            evaluations=(),
            contexts=(),
        )
        return state_session(local), selected, {}

    original = adapter.generate

    async def actual(request):
        assert not storage.inside
        return await original(request)

    adapter.generate = actual
    monkeypatch.setattr(module, "write_transaction", transaction)
    monkeypatch.setattr(module, "read_transaction", transaction)
    monkeypatch.setattr(producer_module, "write_transaction", transaction)
    monkeypatch.setattr(module, "_current", current)

    async def no_audit(*args):
        return None

    monkeypatch.setattr(module, "association_row", no_audit)
    monkeypatch.setattr(producer._store._state, "_commit_on", commit)
    monkeypatch.setattr(producer._store._state, "_receipt", receipt)
    monkeypatch.setattr(producer._store, "session", session)
    await producer.start("execution", storage.state.run_id, storage.state.incident_id, "trace")
    return producer, storage, value, adapter


async def test_actual_port_response_consumption_preserves_original_delta_and_recovers(monkeypatch):
    value = fixture()
    selected = hypothesis(value)
    reply = FakeReply(
        completion_text=json.dumps(response(0, value, proposals=[selected.model_dump(mode="json")]))
    )
    producer, storage, _, adapter = await installed(monkeypatch, [reply])
    admitted = await producer.admit_next("execution")
    assert admitted.basis == admitted.execution.initial_basis
    result = await producer.invoke("execution", source_receipt_ids=())
    before = storage.state
    history = await producer.consume("execution", result.call_id, "consume")
    assert history.basis == bind_incident_state(storage.state)
    assert storage.state.state_version == before.state_version + 1
    assert len(history.consumption.proposal_receipt_ids) == 1
    assert next(iter(storage.receipts.values())).delta == selected.delta
    assert await producer.consume("execution", result.call_id, "consume") == history
    assert history.provider_calls == len(adapter.received) == 1
    assert history.reservation.source_read_count is None
    assert history.reservation.source_read_availability == "not_instrumented"
    assert not adapter.received[0].allowed_tools


async def test_invalid_second_original_proposal_rolls_back_whole_response(monkeypatch):
    value = fixture()
    first, second = hypothesis(value, "one"), hypothesis(value, "two")
    reply = FakeReply(
        completion_text=json.dumps(
            response(
                0, value, proposals=[first.model_dump(mode="json"), second.model_dump(mode="json")]
            )
        )
    )
    producer, storage, _, adapter = await installed(monkeypatch, [reply])
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    before = storage.state
    with pytest.raises(StateTransitionError):
        await producer.consume("execution", result.call_id, "consume")
    assert storage.state == before and not storage.receipts
    assert (await producer.inspect("execution")).consumption is None
    assert len(adapter.received) == 1


async def test_unknown_call_reservation_never_redispatches(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch)
    await producer.admit_next("execution")
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await producer.invoke("execution", source_receipt_ids=())
    assert (await producer.inspect("execution")).reservation is not None
    with pytest.raises(PersistenceError, match="never redispatch"):
        await producer.invoke("execution", source_receipt_ids=())
    assert not adapter.received


async def test_cancelled_actual_call_preserves_result_without_consumption(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch, [FakeReply(hang=True)])
    await producer.admit_next("execution")
    task = asyncio.create_task(producer.invoke("execution", source_receipt_ids=()))
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    history = await producer.inspect("execution")
    assert history.result.result.status == "cancelled" and history.provider_calls == 1
    with pytest.raises(PersistenceError, match="failed"):
        await producer.consume("execution", history.result.result.call_id, "consume")
    assert not storage.receipts and len(adapter.received) == 1


async def test_explicit_ordered_two_delta_response_is_one_atomic_consumption(monkeypatch):
    value = fixture()
    first = hypothesis(value, "one")
    later = deepcopy(value)
    later.state["state_version"] += 1
    second = hypothesis(later, "two")
    reply = FakeReply(
        completion_text=json.dumps(
            response(
                0, value, proposals=[first.model_dump(mode="json"), second.model_dump(mode="json")]
            )
        )
    )
    producer, storage, _, adapter = await installed(monkeypatch, [reply])
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    before = storage.state
    storage.lost = True
    with pytest.raises(CommitOutcomeUnknown):
        await producer.consume("execution", result.call_id, "consume")
    history = await producer.consume("execution", result.call_id, "consume")
    assert len(history.consumption.proposal_receipt_ids) == 2
    assert storage.state.state_version == before.state_version + 2
    assert tuple(r.delta for r in storage.receipts.values()) == (first.delta, second.delta)
    assert len(adapter.received) == 1


async def test_fixed_schedule_admission_is_one_counter_before_fresh_projection(monkeypatch):
    value = fixture()
    updated = deepcopy(value)
    updated.state["state_version"] += 1
    updated.state["routing_metadata"]["retrieval_count"] = 1
    replies = [
        FakeReply(completion_text=json.dumps(response(i, value if i < 2 else updated)))
        for i in range(4)
    ]
    producer, storage, _, adapter = await installed(monkeypatch, replies)
    for ordinal in range(4):
        history = await producer.admit_next("execution")
        assert history.admissions[-1].ordinal == ordinal
        assert await producer.admit_next("execution") == history
        if ordinal == 2:
            assert history.basis.state_version == history.execution.initial_basis.state_version + 1
        result = await producer.invoke("execution", source_receipt_ids=())
        history = await producer.consume("execution", result.call_id, "consume-" + str(ordinal))
    assert history.provider_calls == len(adapter.received) == 4
    assert storage.state.routing_metadata.retrieval_count == 1
    assert storage.state.routing_metadata.replan_count == 0
    assert len(storage.receipts) == 1
    with pytest.raises(PersistenceError, match="schedule ended"):
        await producer.admit_next("execution")
    assert (await producer.consume("execution", "call-0", "consume-0")).basis == history.basis


@pytest.mark.parametrize("mutation", ["role", "basis", "output", "tool"])
async def test_wrong_role_basis_output_and_requested_tools_never_mutate_state(
    monkeypatch, mutation
):
    from incident_platform.inference.model import ToolRequest

    value = fixture()
    document = response(0, value)
    if mutation == "role":
        document = response(1, value)
    elif mutation == "basis":
        document["basis"]["state_version"] += 1
    elif mutation == "output":
        document = response(3, value, output=value.output)
    reply = FakeReply(completion_text=json.dumps(document))
    if mutation == "tool":
        reply = FakeReply(
            tool_requests=(ToolRequest(name="sop.read", version="1.0.0", arguments_json="{}"),)
        )
    producer, storage, _, adapter = await installed(monkeypatch, [reply])
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    with pytest.raises(PersistenceError):
        await producer.consume("execution", result.call_id, "consume")
    assert not storage.receipts and len(adapter.received) == 1


@pytest.mark.parametrize("where", ["reserve", "consume"])
async def test_source_preparation_drift_cannot_publish_reservation_or_state(monkeypatch, where):
    producer, storage, _, adapter = await installed(monkeypatch)
    await producer.admit_next("execution")
    if where == "consume":
        result = await producer.invoke("execution", source_receipt_ids=())
    original = producer._store.material
    calls = 0

    async def changed(*args, **kwargs):
        nonlocal calls
        loaded = await original(*args, **kwargs)
        calls += 1
        if calls == 2:
            object.__setattr__(producer._store.profile, "profile_id", "changed")
        return loaded

    monkeypatch.setattr(producer._store, "material", changed)
    with pytest.raises(PersistenceError, match="profile changed"):
        if where == "reserve":
            await producer.invoke("execution", source_receipt_ids=())
        else:
            await producer.consume("execution", result.call_id, "consume")
    assert not storage.receipts
    assert len(adapter.received) == (1 if where == "consume" else 0)


async def completed(monkeypatch):
    producer, storage, value, adapter = await installed(monkeypatch)
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    history = await producer.consume("execution", result.call_id, "consume")
    return producer, storage, value, adapter, history


@pytest.mark.parametrize(
    "fault",
    [
        "event_identity",
        "sequence",
        "chain",
        "admission_order",
        "admission_basis",
        "admission_counter",
        "admission_state",
        "call_role",
        "call_trace",
        "call_version",
        "call_model",
        "call_settings",
        "call_timeout",
        "call_tools",
        "call_material",
        "source_duplicates",
        "result_call",
        "result_context",
        "result_model",
        "consume_call",
        "consume_before",
        "consume_after",
        "consume_partial",
        "duplicate_result",
        "premature_admission",
        "missing_reservation",
        "missing_result",
    ],
)
async def test_owned_progression_rejects_changed_original_observations(monkeypatch, fault):
    from incident_platform.inference.model import ToolDeclaration
    from incident_platform.persistence.role_episode_history import replay_episodes
    from incident_platform.persistence.role_execution_records import digest, exact_bytes

    _, _, _, _, history = await completed(monkeypatch)
    events = list(deepcopy(history.events))

    def observation(index, **changes):
        events[index] = events[index].model_copy(
            update={"observation": events[index].observation.model_copy(update=changes)}
        )

    reserved = events[1].observation
    request = reserved.request
    if fault == "event_identity":
        events[0] = events[0].model_copy(update={"execution_id": "other"})
    elif fault == "sequence":
        events[0] = events[0].model_copy(update={"sequence": 5})
    elif fault == "chain":
        events[0] = events[0].model_copy(update={"previous_hash": digest(b"other")})
    elif fault == "admission_order":
        observation(0, ordinal=1)
    elif fault == "admission_basis":
        observation(0, before=history.basis.model_copy(update={"state_version": 99}))
    elif fault == "admission_counter":
        observation(0, counter_receipt_id="invented")
    elif fault == "admission_state":
        observation(0, after=history.basis.model_copy(update={"state_version": 99}))
    elif fault.startswith("call_"):
        field = fault.removeprefix("call_")
        if field in {"role", "trace", "version"}:
            key, value = {
                "role": ("role", "planning"),
                "trace": ("trace_id", "other"),
                "version": ("state_version", 99),
            }[field]
            request = request.model_copy(
                update={"context": request.context.model_copy(update={key: value})}
            )
        elif field == "model":
            request = request.model_copy(
                update={"model": request.model.model_copy(update={"model_id": "other"})}
            )
        elif field == "settings":
            request = request.model_copy(
                update={"settings": request.settings.model_copy(update={"temperature": 0.75})}
            )
        elif field == "timeout":
            request = request.model_copy(update={"timeout_ms": request.timeout_ms + 1})
        elif field == "tools":
            request = request.model_copy(
                update={"allowed_tools": (ToolDeclaration(name="sop.read", version="1.0.0"),)}
            )
        else:
            selected = reserved.material.selection.model_copy(
                update={"state": history.basis.model_copy(update={"state_version": 99})}
            )
            observation(1, material=reserved.material.model_copy(update={"selection": selected}))
        if field != "material":
            observation(1, request=request)
    elif fault == "source_duplicates":
        observation(1, source_receipt_ids=("same", "same"))
    elif fault.startswith("result_"):
        result = events[2].observation.result
        change = {
            "result_call": {"call_id": "other"},
            "result_context": {"context": result.context.model_copy(update={"trace_id": "other"})},
            "result_model": {
                "requested_model": result.requested_model.model_copy(update={"model_id": "other"})
            },
        }[fault]
        observation(2, result=result.model_copy(update=change))
    elif fault == "consume_call":
        observation(3, call_id="other")
    elif fault == "consume_before":
        observation(3, before=history.basis.model_copy(update={"state_version": 99}))
    elif fault == "consume_after":
        observation(3, after=history.basis.model_copy(update={"state_version": 99}))
    elif fault == "consume_partial":
        observation(3, proposal_receipt_ids=("invented",))
    elif fault == "duplicate_result":
        events.insert(3, events[2])
    elif fault == "premature_admission":
        events.insert(1, events[0])
    elif fault == "missing_reservation":
        events.pop(1)
    else:
        events.pop(2)
    previous = digest(exact_bytes(history.execution))
    for index, event in enumerate(events):
        updates = {}
        if fault != "sequence":
            updates["sequence"] = index
        if fault != "chain":
            updates["previous_hash"] = previous
        events[index] = event.model_copy(update=updates)
        previous = digest(exact_bytes(events[index]))
    with pytest.raises(PersistenceError):
        replay_episodes(history.execution, tuple(events))


@pytest.mark.parametrize("fault", ["profile", "owner", "header", "event", "receipt"])
async def test_actual_owned_storage_rejects_changed_binding(monkeypatch, fault):
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.role_execution_records import exact_bytes

    producer, storage, _, _, history = await completed(monkeypatch)
    if fault == "profile":
        object.__setattr__(producer._store.profile, "profile_id", "other")
    elif fault == "owner":
        producer._store.owner_id = "other"
    elif fault == "header":
        storage.rows["role_episode_executions"][0]["state_version"] = 99
    elif fault == "event":
        storage.rows["role_episode_events"][0]["sequence"] = 99
    else:
        # Original empty response must not acquire a caller-declared State advance.
        altered = history.events[-1].model_copy(
            update={
                "observation": history.consumption.model_copy(
                    update={
                        "after": history.basis.model_copy(
                            update={"state_hash": history.execution.profile_hash}
                        )
                    }
                )
            }
        )
        raw = exact_bytes(altered)
        storage.rows["role_episode_events"][-1].update(
            document=raw, storage_sha256=storage_digest(raw)
        )
    with pytest.raises(PersistenceError):
        await producer.inspect("execution")


async def test_model_counter_operation_rejected_in_retrieval_episode(monkeypatch):
    value = fixture()
    later = deepcopy(value)
    later.state["state_version"] += 1
    later.state["routing_metadata"]["retrieval_count"] = 1
    forbidden = proposal(
        later, {"op": "increment_routing_counter", "counter": "retrieval"}, actor_index=2
    )
    replies = [FakeReply(completion_text=json.dumps(response(i, value))) for i in range(2)]
    replies.append(
        FakeReply(
            completion_text=json.dumps(
                response(2, later, proposals=[forbidden.model_dump(mode="json")])
            )
        )
    )
    producer, storage, _, adapter = await installed(monkeypatch, replies)
    for ordinal in range(2):
        await producer.admit_next("execution")
        result = await producer.invoke("execution", source_receipt_ids=())
        await producer.consume("execution", result.call_id, "consume-" + str(ordinal))
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    with pytest.raises(PersistenceError, match="only installed admission"):
        await producer.consume("execution", result.call_id, "counter-forgery")
    assert storage.state.routing_metadata.retrieval_count == 1
    assert len(storage.receipts) == 1 and len(adapter.received) == 3


@pytest.mark.parametrize("limit", ["calls", "retrieval"])
async def test_actual_fixed_admission_honors_independent_frozen_bounds(monkeypatch, limit):
    value, profile = episode_profile()
    bound = profile.bounds.model_copy(
        update={"max_agent_calls": 0} if limit == "calls" else {"max_retrievals": 0}
    )
    profile = profile.model_copy(update={"bounds": bound})
    replies = [FakeReply(completion_text=json.dumps(response(i, value))) for i in range(2)]
    producer, storage, _, adapter = await installed(monkeypatch, replies, profile=profile)
    if limit == "retrieval":
        for ordinal in range(2):
            await producer.admit_next("execution")
            result = await producer.invoke("execution", source_receipt_ids=())
            await producer.consume("execution", result.call_id, "consume-" + str(ordinal))
    with pytest.raises(PersistenceError, match="budget exhausted"):
        await producer.admit_next("execution")
    assert not storage.receipts
    assert len(adapter.received) == (2 if limit == "retrieval" else 0)


def test_episode_migration_matches_exact_append_only_tables():
    import importlib.util
    from pathlib import Path

    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateTable

    from incident_platform.persistence.schema import role_episode_events, role_episode_executions

    path = Path(__file__).resolve().parents[1] / "alembic/versions/0007_owned_role_episodes.py"
    spec = importlib.util.spec_from_file_location("episode_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.down_revision == "0006_role_terminal_intents"
    for table in (role_episode_events, role_episode_executions):
        assert (
            str(CreateTable(table).compile(dialect=postgresql.dialect())).strip()
            in module.STATEMENTS
        )
        assert any(
            f"ON {table.name} FOR EACH STATEMENT" in statement for statement in module.STATEMENTS
        )
    assert not any("ALTER TABLE" in statement for statement in module.STATEMENTS)


@pytest.mark.parametrize("fault", ["roles", "timeout", "hash"])
def test_exact_episode_profile_rejects_incompatible_installation(fault):
    from pydantic import ValidationError

    from incident_platform.persistence.role_episode_records import EpisodeExecution
    from incident_platform.persistence.role_execution_records import digest

    value, profile = episode_profile()
    document = profile.model_dump(mode="json")
    if fault == "roles":
        document["resources"]["roles"][0]["instructions"] = "Different installed instructions"
    elif fault == "timeout":
        document["timeout_ms"] = document["limits"]["max_timeout_ms"] + 1
    else:
        with pytest.raises(ValidationError, match="hash"):
            EpisodeExecution(
                schema_id="owned_role_episode_execution",
                schema_version="1.0.0",
                execution_id="execution",
                owner_id="owner",
                trace_id="trace",
                initial_basis=bind_incident_state(value.state),
                profile=profile,
                profile_hash=digest(b"different"),
            )
        return
    with pytest.raises(ValidationError):
        EpisodeProfile.model_validate(document)


async def test_unknown_execution_current_scope_and_idempotent_start(monkeypatch):
    producer, storage, _, _ = await installed(monkeypatch)
    original = (await producer.inspect("execution")).execution
    assert (
        await producer.start(
            "execution", original.initial_basis.run_id, original.initial_basis.incident_id, "trace"
        )
    ).execution == original
    with pytest.raises(PersistenceError, match="another original scope"):
        await producer.start(
            "execution",
            original.initial_basis.run_id,
            original.initial_basis.incident_id,
            "other-trace",
        )
    storage.state = storage.state.model_copy(
        update={"state_version": storage.state.state_version + 1}
    )
    with pytest.raises(PersistenceError, match="no longer current"):
        await producer.admit_next("execution")
    storage.rows.clear()
    with pytest.raises(PersistenceError, match="actual owned execution"):
        await producer.inspect("execution")
    storage.state = storage.state.model_copy(
        update={
            "routing_metadata": storage.state.routing_metadata.model_copy(
                update={"retrieval_count": 1}
            )
        }
    )
    with pytest.raises(PersistenceError, match="zero-episode"):
        await producer.start(
            "new", original.initial_basis.run_id, original.initial_basis.incident_id, "trace"
        )


@pytest.mark.parametrize("when", ["before", "final"])
async def test_exact_source_material_drift_rolls_back_response(monkeypatch, when):
    producer, storage, _, _ = await installed(monkeypatch)
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    original = producer._store.material
    calls = 0

    async def changed(*args, **kwargs):
        nonlocal calls
        session, material, artifacts = await original(*args, **kwargs)
        calls += 1
        if calls == (1 if when == "before" else 2):
            policy = material.policy.model_copy(
                update={"max_evaluations": material.policy.max_evaluations + 1}
            )
            material = material.model_copy(update={"policy": policy})
        return session, material, artifacts

    monkeypatch.setattr(producer._store, "material", changed)
    with pytest.raises(PersistenceError, match="material changed"):
        await producer.consume("execution", result.call_id, "consume")
    assert not storage.receipts
    assert (await producer.inspect("execution")).consumption is None


async def test_source_material_change_after_reservation_rolls_back_before_call(monkeypatch):
    producer, storage, _, adapter = await installed(monkeypatch)
    await producer.admit_next("execution")
    original = producer._store.material
    calls = 0

    async def changed(*args, **kwargs):
        nonlocal calls
        session, material, artifacts = await original(*args, **kwargs)
        calls += 1
        if calls == 2:
            material = material.model_copy(
                update={"policy": material.policy.model_copy(update={"max_contexts": 99})}
            )
        return session, material, artifacts

    monkeypatch.setattr(producer._store, "material", changed)
    with pytest.raises(PersistenceError, match="sources changed"):
        await producer.invoke("execution", source_receipt_ids=())
    assert not adapter.received and not storage.receipts
    assert (await producer.inspect("execution")).reservation is None


@pytest.mark.parametrize("fault", ["missing", "final", "domain_audit"])
async def test_recovery_requires_actual_original_state_receipts(monkeypatch, fault):
    from dataclasses import replace

    from incident_platform.persistence import role_episode_store as module

    value = fixture()
    item = hypothesis(value)
    producer, storage, _, _ = await installed(
        monkeypatch,
        [
            FakeReply(
                completion_text=json.dumps(
                    response(0, value, proposals=[item.model_dump(mode="json")])
                )
            )
        ],
    )
    await producer.admit_next("execution")
    result = await producer.invoke("execution", source_receipt_ids=())
    await producer.consume("execution", result.call_id, "consume")
    identity = next(iter(storage.receipts))
    if fault == "missing":
        storage.receipts.clear()
    elif fault == "final":
        receipt = storage.receipts[identity]
        storage.receipts[identity] = replace(
            receipt,
            after=receipt.after.model_copy(update={"state_hash": receipt.before.state_hash}),
        )
    else:

        async def wrong_audit(*args):
            return {"unexpected": "source audit"}

        monkeypatch.setattr(module, "association_row", wrong_audit)
    with pytest.raises(PersistenceError):
        await producer.inspect("execution")


async def test_missing_accepted_admission_receipt_is_not_restored_from_event(monkeypatch):
    value = fixture()
    producer, storage, _, _ = await installed(
        monkeypatch, [FakeReply(completion_text=json.dumps(response(i, value))) for i in range(2)]
    )
    for ordinal in range(2):
        await producer.admit_next("execution")
        result = await producer.invoke("execution", source_receipt_ids=())
        await producer.consume("execution", result.call_id, "consume-" + str(ordinal))
    await producer.admit_next("execution")
    storage.receipts.clear()
    with pytest.raises(PersistenceError, match="counter receipt differs"):
        await producer.inspect("execution")


async def test_response_identity_cannot_be_reassigned(monkeypatch):
    producer, _, _, _, history = await completed(monkeypatch)
    with pytest.raises(PersistenceError, match="another original response"):
        await producer.consume("execution", history.consumption.call_id, "different")
    other, _, _, _ = await installed(monkeypatch)
    await other.admit_next("execution")
    await other.invoke("execution", source_receipt_ids=())
    with pytest.raises(PersistenceError, match="original owned call"):
        await other.consume("execution", "not-original", "consume")


@pytest.mark.parametrize("fault", [None, "empty", "duplicate", "missing", "stale", "limit"])
async def test_source_session_uses_actual_selected_owner_and_scope(monkeypatch, fault):
    from full_output_fixtures import CurrentEvaluations

    from incident_platform.persistence import role_episode_store as module
    from incident_platform.persistence.role_episode_store import RoleEpisodeStore
    from incident_platform.sop.evaluation import load_sop_evaluation_json

    producer, storage, value, _ = await installed(monkeypatch)
    producer._store.sources._resolver = object()
    value.sources._evidence = dict(value.sources.records)
    production = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    reference = value.context.sop_evaluations[0]
    seen = []

    async def reader(*args):
        return value.sources

    async def view(connection, ids, basis, *, position):
        seen.append((ids, basis, position))
        return SimpleNamespace(
            sop_reader=value.sources,
            evaluation_owner=CurrentEvaluations(value),
            context_service=None,
        )

    async def known(connection, identity):
        if fault == "missing":
            return None
        basis = bind_incident_state(storage.state)
        if fault == "stale":
            basis = basis.model_copy(update={"state_version": basis.state_version + 1})
        return SimpleNamespace(basis=basis, reference=reference, artifact=production)

    producer._store.sources.load_verified_view_on = view
    monkeypatch.setattr(module, "state_source_reader", reader)
    monkeypatch.setattr(module, "_known", known)
    ids = () if fault == "empty" else ("source", "source") if fault == "duplicate" else ("source",)
    if fault == "limit":
        ids = tuple("source-" + str(n) for n in range(100))
    if fault in {"duplicate", "missing", "stale", "limit"}:
        with pytest.raises(ValueError if fault == "duplicate" else PersistenceError):
            await RoleEpisodeStore.session(producer._store, object(), storage.state, ids)
    else:
        session, selected, artifacts = await RoleEpisodeStore.session(
            producer._store, object(), storage.state, ids
        )
        assert selected.state == bind_incident_state(storage.state)
        assert selected.evaluations == (() if fault == "empty" else (reference,))
        if fault == "empty":
            assert not seen and not artifacts and session.evaluation_owner.load(reference) is None
        else:
            assert artifacts[reference] == production
            assert session.source_factory.evaluation(reference) == production
            assert seen == [(ids, selected.state, "current")]


async def test_provider_substitution_and_missing_live_result_fail_closed(monkeypatch):
    from incident_platform.persistence import role_episode_producer as module

    producer, _, _, adapter = await installed(monkeypatch)
    await producer.admit_next("execution")
    producer._adapter = SimpleNamespace(provider="different")
    with pytest.raises(PersistenceError, match="actual provider"):
        await producer.invoke("execution", source_receipt_ids=())
    producer._adapter = adapter
    original = module.InferencePort.invoke

    async def lost(port, request):
        result = await original(port, request)
        port._recorder._results.clear()
        return result

    monkeypatch.setattr(module.InferencePort, "invoke", lost)
    with pytest.raises(PersistenceError, match="actual port observation"):
        await producer.invoke("execution", source_receipt_ids=())
    assert len(adapter.received) == 1
    assert (await producer.inspect("execution")).result is None


@pytest.mark.parametrize("retain_failure", [False, True])
async def test_cancellation_with_unknown_observation_never_authorizes_redispatch(
    monkeypatch, retain_failure
):
    from incident_platform.persistence import role_episode_producer as module

    producer, _, _, adapter = await installed(monkeypatch, [FakeReply(hang=True)])
    await producer.admit_next("execution")
    if retain_failure:

        async def unavailable(*args):
            raise PersistenceError("STORAGE_UNAVAILABLE", "synthetic unavailable observation")

        monkeypatch.setattr(producer, "_observe", unavailable)
    else:

        async def cancelled(port, request):
            raise asyncio.CancelledError()

        monkeypatch.setattr(module.InferencePort, "invoke", cancelled)
    task = asyncio.create_task(producer.invoke("execution", source_receipt_ids=()))
    if retain_failure:
        await adapter.call_started(0).wait()
        task.cancel()
    with pytest.raises(asyncio.CancelledError) as captured:
        await task
    if retain_failure:
        assert "OWNED_EPISODE_RESULT_RETENTION_UNCERTAIN" in captured.value.__notes__
    with pytest.raises(PersistenceError, match="never redispatch"):
        await producer.invoke("execution", source_receipt_ids=())


@pytest.mark.parametrize("substitute", [False, True])
async def test_episode_source_material_callback_cannot_substitute_sop(monkeypatch, substitute):
    from test_fixed_workflow import changing_final_sop_read, selected_scope

    from incident_platform.sop.evaluation import hash_sop_evaluation

    value = fixture()
    replies = [FakeReply(completion_text=json.dumps(response(i, value))) for i in range(2)]
    producer, storage, _, adapter = await installed(monkeypatch, replies)
    for ordinal in range(2):
        await producer.admit_next("execution")
        result = await producer.invoke("execution", source_receipt_ids=())
        await producer.consume("execution", result.call_id, f"consume-{ordinal}")
    await producer.admit_next("execution")
    # A new application-owned evaluation is produced at the actual admission basis.
    current = fixture(state=storage.state.model_dump(mode="json"))
    session = state_session(current)
    selected = selected_scope(current)
    changing_final_sop_read(monkeypatch, current, substitute=substitute)

    async def source_session(connection, state, ids, *, position="current"):
        assert ids == ("owned-source-receipt",)
        assert state == session.current_state
        return session, selected, {}

    monkeypatch.setattr(producer._store, "session", source_session)
    adapter._replies.append(FakeReply(completion_text=json.dumps(response(2, current))))
    if substitute:
        with pytest.raises(ValueError, match="retained SOP identity mismatch"):
            await producer.invoke("execution", source_receipt_ids=("owned-source-receipt",))
        assert (await producer.inspect("execution")).reservation is None
        assert len(adapter.received) == 2
    else:
        await producer.invoke("execution", source_receipt_ids=("owned-source-receipt",))
        retained = (await producer.inspect("execution")).reservation.material
        assert hash_sop_evaluation(retained.evaluations[0]) == selected.evaluations[0].artifact_hash
        assert len(adapter.received) == 3
