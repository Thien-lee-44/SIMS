"""Actual PostgreSQL history association/snapshot tests; no model or operator grant."""

import pytest
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import storage_digest
from incident_platform.persistence.terminal_commands import _wire
from incident_platform.persistence.terminal_history import (
    _read_on,
    inspect_terminal_history,
    read_terminal_history,
)
from incident_platform.persistence.transaction import read_transaction
from sqlalchemy import text
from test_terminal_commands import installed_case


@pytest.mark.parametrize("version", [2, 3])
async def test_owned_history_is_complete_detached_and_does_not_redispatch(
    store, version
):
    commands, request, _, judge, state = await installed_case(store, version)
    outcome = await commands.submit(request)
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert inspect_terminal_history(history) == outcome.state
    assert history.states == (state, outcome.state)
    assert len(history.deltas) == len(history.receipts) == len(history.commands) == 1
    retained = history.commands[0]
    assert retained.request == request and retained.outcome == outcome
    assert retained.pending_event == await commands.pending_event(request.event_id)
    assert retained.preparation.assessment is not None
    assert judge.calls == 1
    # Detached inspection does not make a new owner call or source/semantic check.
    await store.engine.dispose()
    assert inspect_terminal_history(history) == outcome.state and judge.calls == 1


@pytest.mark.parametrize("prepared", [False, True])
async def test_unresolved_reservation_retains_absence_not_invented_durable_status(
    store, prepared
):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    if prepared:
        observation = await commands._prepare(request, created)
        await commands._retain_preparation(request, observation)
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.deltas == history.receipts == ()
    item = history.commands[0]
    assert item.outcome is None and item.pending_event is None
    assert (item.preparation is not None) is prepared
    assert judge.calls == int(prepared)


async def test_history_snapshot_excludes_concurrent_later_commit(store):
    commands, request, _, judge, state = await installed_case(store)
    async with read_transaction(store.engine) as connection:
        first = await _read_on(commands, connection, state.run_id, state.incident_id)
        outcome = await commands.submit(request)
        second = await _read_on(commands, connection, state.run_id, state.incident_id)
    assert first == second and first.states == (state,) and first.commands == ()
    latest = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert latest.states[-1] == outcome.state and judge.calls == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_preparation",
        "missing_event",
        "rehash_preparation",
        "event_index",
        "command_index",
    ],
)
async def test_owned_history_rejects_missing_tampered_or_misindexed_records(
    store, mutation
):
    commands, request, _, _, state = await installed_case(store)
    await commands.submit(request)
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    table = {
        "missing_preparation": "terminal_preparations",
        "missing_event": "terminal_outbox",
        "rehash_preparation": "terminal_preparations",
        "event_index": "terminal_outbox",
        "command_index": "terminal_commands",
    }[mutation]
    async with store.engine.begin() as connection:
        # Test-only corruption in an isolated schema; production append-only triggers stay intact.
        await connection.execute(
            text(f"ALTER TABLE {table} DISABLE TRIGGER immutable_history")
        )
        if mutation.startswith("missing"):
            await connection.execute(text(f"DELETE FROM {table}"))
        elif mutation == "rehash_preparation":
            original = history.commands[0].preparation
            altered = original.model_copy(update={"command_id": "other-command"})
            raw = _wire(altered)
            await connection.execute(
                text(
                    "UPDATE terminal_preparations SET document=:document, storage_sha256=:digest"
                ),
                {"document": raw, "digest": storage_digest(raw)},
            )
        elif mutation == "event_index":
            await connection.execute(
                text("UPDATE terminal_outbox SET event_id='other-event'")
            )
        else:
            await connection.execute(
                text(
                    "UPDATE terminal_commands SET created_at='2026-10-25T08:00:00.000000Z'"
                )
            )
    with pytest.raises(PersistenceError):
        await read_terminal_history(commands, state.run_id, state.incident_id)


async def test_history_does_not_admit_an_unregistered_scope(store):
    commands, _, _, judge, state = await installed_case(store)
    with pytest.raises(PersistenceError, match="canonical incident"):
        await read_terminal_history(commands, state.run_id, "different-incident")
    assert judge.calls == 0


async def test_source_invalid_candidate_retains_failed_history_without_a_commit(store):
    from incident_platform.persistence.terminal_records import TerminalCommandRequest

    commands, original, _, judge, state = await installed_case(store)
    document = original.model_dump(mode="json")
    document["intent"]["candidate"]["proposed_actions"][0]["sop_refs"][0]["step_ref"][
        "step_id"
    ] = "unregistered-step"
    request = TerminalCommandRequest.model_validate(document)
    async with store.engine.begin() as connection:
        # This independent test-owned execution returned a typed but source-invalid citation.
        await connection.execute(
            text("UPDATE synthetic_execution_authority SET intent=:intent"),
            {"intent": _wire(request.intent).decode()},
        )
    with pytest.raises(PersistenceError) as rejected:
        await commands.submit(request)
    assert rejected.value.code == "TERMINAL_SOURCE_REJECTED"
    outcome = await commands.outcome(request.command_id)
    assert outcome.disposition == "failed" and judge.calls == 0
    assert outcome.failure_code == "TERMINAL_SOURCE_REJECTED"
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.receipts == history.deltas == ()
    assert history.commands[0].outcome == outcome
    assert history.commands[0].preparation is None
    assert history.commands[0].pending_event is None


async def test_valid_information_request_retains_nonterminal_history_without_a_commit(
    store,
):
    from full_output_fixtures import fixture
    from sop_engine_fixtures import evidence

    value = fixture(records=[evidence({})])
    commands, request, _, judge, state = await installed_case(store, value=value)
    assert request.intent.candidate.recommended_decision == "request_information"
    assert request.intent.candidate.mandatory_missing_information
    outcome = await commands.submit(request)
    assert outcome.disposition == "not_terminal" and judge.calls == 1
    history = await read_terminal_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.receipts == history.deltas == ()
    assert history.commands[0].outcome == outcome
    prepared = history.commands[0].preparation
    assert prepared.acceptance.outcome == "information_required"
    assert prepared.assessment is prepared.delta is None
    assert history.commands[0].pending_event is None
