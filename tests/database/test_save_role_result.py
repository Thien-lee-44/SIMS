"""Check final role results and state version conflicts in PostgreSQL."""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from state_storage_test_data import counter_delta
from test_role_call_runner import prepare_model_run
from test_role_history_store import Observations
from test_save_role_decisions import selection

from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.decisions.role_decision_commands import (
    RoleDecisionCommandStore,
)
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.state.binding import bind_incident_state


async def ready(store):
    producer, value, adapter, receipt, state = await prepare_model_run(store)
    await producer.invoke("active-test-execution", "planning")
    await producer.accept(
        "active-test-execution",
        value.context,
        source_receipt_ids=(receipt.receipt_id,),
        recorder=Observations(),
    )
    history = await producer.inspect("active-test-execution")
    commands = RoleDecisionCommandStore(
        producer, clock=lambda: "2025-01-01T00:00:00.000Z"
    )
    return commands, selection(history), producer, adapter, state


async def test_finish_result_commits_once_and_recovers_the_original_state(
    store,
):
    commands, request, producer, adapter, state = await ready(store)
    outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_COMMITTED
    assert len(adapter.received) == 2
    decision_state = await commands._commands.current(state.run_id, state.incident_id)
    assert decision_state.active_basis == bind_incident_state(state)
    assert decision_state.state_version == state.state_version + 1
    assert (
        decision_state.final_decision
        == (await producer.inspect("active-test-execution")).completed.decision
    )
    restarted = RoleDecisionCommandStore(
        producer, clock=lambda: "2026-01-01T00:00:00.000Z"
    )
    assert await restarted.submit(request) == outcome
    assert await restarted.outcome(request) == outcome
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        for table in (
            "role_completion_intents",
            "decision_commands",
            "decision_preparations",
            "decision_outcomes",
            "decision_outbox",
        ):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 1
    changed = request.model_copy(
        update={"completion_sequence": request.completion_sequence - 1}
    )
    with pytest.raises(PersistenceError):
        await restarted.submit(changed)
    assert len(adapter.received) == 2


@pytest.mark.parametrize("stage", ["intent", "finishing"])
async def test_saved_result_is_read_after_lost_commit_reply(
    store, monkeypatch, stage
):
    commands, request, _, adapter, state = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = "role_completion_intents" if stage == "intent" else "decision_outcomes"
        count = (
            await transaction.connection.execute(text(f"SELECT count(*) FROM {table}"))
        ).scalar_one()
        await original(transaction)
        if count == 1 and not lost:
            lost = True
            raise TimeoutError("synthetic lost acknowledgement")

    monkeypatch.setattr(AsyncTransaction, "commit", commit)
    with pytest.raises(CommitOutcomeUnknown):
        await commands.submit(request)
    monkeypatch.setattr(AsyncTransaction, "commit", original)
    outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_COMMITTED and len(adapter.received) == 2
    decision_state = await commands._commands.current(state.run_id, state.incident_id)
    assert decision_state.state_version == state.state_version + 1


async def test_decision_step_rejects_changed_current_state_before_reservation(store):
    commands, request, _, adapter, state = await ready(store)
    await store.commit_delta(
        bind_incident_state(state),
        counter_delta(state.state_version, delta_id="after-model-result"),
        receipt_id="after-model-result-receipt",
    )
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        for table in ("role_completion_intents", "decision_commands", "decision_outbox"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 0


async def test_final_material_callback_drift_rolls_back_decision_publication(
    store, monkeypatch
):
    from types import SimpleNamespace

    from incident_platform.persistence.decisions import final_decision_commands as module

    commands, request, producer, adapter, state = await ready(store)
    original = module.load_decision_sources
    original_profile_id = producer._history_store.profile.profile_id
    material_calls = 0

    async def loaded(*args):
        source = await original(*args)

        def material(selected):
            nonlocal material_calls
            result = source.material(selected)
            material_calls += 1
            if material_calls == 2:
                object.__setattr__(
                    producer._history_store.profile, "profile_id", "late-drift"
                )
            return result

        return SimpleNamespace(material=material)

    monkeypatch.setattr(module, "load_decision_sources", loaded)
    with pytest.raises(PersistenceError, match="the configured roles or model adapter changed"):
        await commands.submit(request)
    assert material_calls == 2 and len(adapter.received) == 2
    assert await store.current_state(state.run_id, state.incident_id) == state
    async with store.engine.connect() as connection:
        for table in ("decision_outcomes", "decision_outbox"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 0
    monkeypatch.setattr(module, "load_decision_sources", original)
    object.__setattr__(producer._history_store.profile, "profile_id", original_profile_id)
    assert (await commands.submit(request)).disposition == DECISION_COMMITTED
    assert len(adapter.received) == 2
