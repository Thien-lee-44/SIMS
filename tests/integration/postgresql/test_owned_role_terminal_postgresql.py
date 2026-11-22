"""Real owned journal to terminal CAS definitions; requires PostgreSQL execution."""

import pytest
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.role_terminal_commands import (
    RoleTerminalCommandStore,
)
from incident_platform.state.binding import bind_incident_state
from persistence_fixtures import counter_delta
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncTransaction
from test_live_role_producer import live_case
from test_owned_role_execution import Observations
from test_role_terminal_commands import selection


async def ready(store):
    producer, value, adapter, receipt, state = await live_case(store)
    await producer.invoke("live-execution", "planning")
    await producer.accept(
        "live-execution",
        value.context,
        source_receipt_ids=(receipt.receipt_id,),
        recorder=Observations(),
    )
    history = await producer.inspect("live-execution")
    commands = RoleTerminalCommandStore(
        producer, clock=lambda: "2025-01-01T00:00:00.000Z"
    )
    return commands, selection(history), producer, adapter, state


async def test_actual_owned_completion_finalizes_once_and_recovers_historical_basis(
    store,
):
    commands, request, producer, adapter, state = await ready(store)
    outcome = await commands.submit(request)
    assert outcome.disposition == "committed"
    assert len(adapter.received) == 2
    terminal = await commands._commands.current(state.run_id, state.incident_id)
    assert terminal.active_basis == bind_incident_state(state)
    assert terminal.state_version == state.state_version + 1
    assert (
        terminal.terminal
        == (await producer.inspect("live-execution")).completed.decision
    )
    restarted = RoleTerminalCommandStore(
        producer, clock=lambda: "2026-01-01T00:00:00.000Z"
    )
    assert await restarted.submit(request) == outcome
    assert await restarted.outcome(request) == outcome
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        for table in (
            "role_terminal_intents",
            "terminal_commands",
            "terminal_preparations",
            "terminal_outcomes",
            "terminal_outbox",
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


@pytest.mark.parametrize("stage", ["intent", "terminal"])
async def test_lost_commit_ack_reconciles_without_reverification(
    store, monkeypatch, stage
):
    commands, request, _, adapter, state = await ready(store)
    original = AsyncTransaction.commit
    lost = False

    async def commit(transaction):
        nonlocal lost
        table = "role_terminal_intents" if stage == "intent" else "terminal_outcomes"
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
    assert outcome.disposition == "committed" and len(adapter.received) == 2
    terminal = await commands._commands.current(state.run_id, state.incident_id)
    assert terminal.state_version == state.state_version + 1


async def test_changed_canonical_head_rejects_before_reservation(store):
    commands, request, _, adapter, state = await ready(store)
    await store.commit_delta(
        bind_incident_state(state),
        counter_delta(state.state_version, delta_id="after-live"),
        receipt_id="after-live-receipt",
    )
    with pytest.raises(PersistenceError):
        await commands.submit(request)
    assert len(adapter.received) == 2
    async with store.engine.connect() as connection:
        for table in ("role_terminal_intents", "terminal_commands", "terminal_outbox"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 0


async def test_final_material_callback_drift_rolls_back_terminal_publication(
    store, monkeypatch
):
    from types import SimpleNamespace

    from incident_platform.persistence import terminal_commands as module

    commands, request, producer, adapter, state = await ready(store)
    original = module.load_terminal_sources
    original_profile_id = producer._journal.profile.profile_id
    material_calls = 0

    async def loaded(*args):
        source = await original(*args)

        def material(selected):
            nonlocal material_calls
            result = source.material(selected)
            material_calls += 1
            if material_calls == 2:
                object.__setattr__(
                    producer._journal.profile, "profile_id", "late-drift"
                )
            return result

        return SimpleNamespace(material=material)

    monkeypatch.setattr(module, "load_terminal_sources", loaded)
    with pytest.raises(PersistenceError, match="installed profile"):
        await commands.submit(request)
    assert material_calls == 2 and len(adapter.received) == 2
    assert await store.current_state(state.run_id, state.incident_id) == state
    async with store.engine.connect() as connection:
        for table in ("terminal_outcomes", "terminal_outbox"):
            assert (
                await connection.execute(text(f"SELECT count(*) FROM {table}"))
            ).scalar_one() == 0
    monkeypatch.setattr(module, "load_terminal_sources", original)
    object.__setattr__(producer._journal.profile, "profile_id", original_profile_id)
    assert (await commands.submit(request)).disposition == "committed"
    assert len(adapter.received) == 2
