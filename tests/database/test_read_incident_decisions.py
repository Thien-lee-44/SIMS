"""Check saved incident decisions and linked history in PostgreSQL."""

import pytest
from sqlalchemy import text
from test_save_incident_decisions import installed_case

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.output.model import OutputKind
from incident_platform.persistence.decisions.final_decision_commands import _wire
from incident_platform.persistence.decisions.final_decision_history import (
    _read_on,
    inspect_decision_history,
    read_decision_history,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_NOT_FINISHED,
    DECISION_REVIEW_FAILED,
)
from incident_platform.persistence.errors import (
    DECISION_SOURCE_REJECTED,
    INCIDENT_NOT_REGISTERED,
    PersistenceError,
)
from incident_platform.persistence.transaction import read_transaction


@pytest.mark.parametrize("output_kind", [OutputKind.STATE, OutputKind.WITH_CONTEXT])
async def test_committed_history_stays_readable_without_a_new_model_call(
    store, output_kind
):
    commands, request, _, judge, state = await installed_case(store, output_kind)
    outcome = await commands.submit(request)
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert inspect_decision_history(history) == outcome.state
    assert history.states == (state, outcome.state)
    assert len(history.deltas) == len(history.receipts) == len(history.commands) == 1
    saved = history.commands[0]
    assert saved.request == request and saved.outcome == outcome
    assert saved.event_to_send == await commands.find_decision_to_send(request.event_id)
    assert saved.preparation.assessment is not None
    assert judge.calls == 1
    # Inspection reads saved records without reopening source services or calling the verifier.
    await store.engine.dispose()
    assert inspect_decision_history(history) == outcome.state and judge.calls == 1


@pytest.mark.parametrize("prepared", [False, True])
async def test_unresolved_reservation_keeps_absence_not_invented_durable_status(
    store, prepared
):
    commands, request, _, judge, state = await installed_case(store)
    _, created = await commands._reserve(request)
    if prepared:
        observation = await commands._prepare(request, created)
        await commands._save_preparation(request, observation)
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.deltas == history.receipts == ()
    item = history.commands[0]
    assert item.outcome is None and item.event_to_send is None
    assert (item.preparation is not None) is prepared
    assert judge.calls == int(prepared)


async def test_open_history_view_excludes_a_later_commit(store):
    commands, request, _, judge, state = await installed_case(store)
    async with read_transaction(store.engine) as connection:
        first = await _read_on(commands, connection, state.run_id, state.incident_id)
        outcome = await commands.submit(request)
        second = await _read_on(commands, connection, state.run_id, state.incident_id)
    assert first == second and first.states == (state,) and first.commands == ()
    latest = await read_decision_history(commands, state.run_id, state.incident_id)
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
async def test_committed_history_rejects_missing_or_changed_records_and_bad_indexes(
    store, mutation
):
    commands, request, _, _, state = await installed_case(store)
    await commands.submit(request)
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    table = {
        "missing_preparation": "decision_preparations",
        "missing_event": "decision_outbox",
        "rehash_preparation": "decision_preparations",
        "event_index": "decision_outbox",
        "command_index": "decision_commands",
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
                    "UPDATE decision_preparations SET document=:document, storage_sha256=:digest"
                ),
                {"document": raw, "digest": hash_bytes(raw)},
            )
        elif mutation == "event_index":
            await connection.execute(
                text("UPDATE decision_outbox SET event_id='other-event'")
            )
        else:
            await connection.execute(
                text(
                    "UPDATE decision_commands SET created_at='2026-10-25T08:00:00.000000Z'"
                )
            )
    with pytest.raises(PersistenceError):
        await read_decision_history(commands, state.run_id, state.incident_id)


async def test_history_does_not_admit_an_unregistered_scope(store):
    commands, _, _, judge, state = await installed_case(store)
    with pytest.raises(PersistenceError) as caught:
        await read_decision_history(commands, state.run_id, "different-incident")
    assert caught.value.code == INCIDENT_NOT_REGISTERED
    assert judge.calls == 0


async def test_source_invalid_candidate_keeps_failed_history_without_a_commit(store):
    from incident_platform.persistence.decisions.final_decision_records import (
        DecisionCommandRequest,
    )

    commands, original, _, judge, state = await installed_case(store)
    document = original.model_dump(mode="json")
    document["intent"]["candidate"]["proposed_actions"][0]["sop_refs"][0]["step_ref"][
        "step_id"
    ] = "unregistered-step"
    request = DecisionCommandRequest.model_validate(document)
    async with store.engine.begin() as connection:
        # This run returned a citation with the expected fields and the wrong source.
        await connection.execute(
            text("UPDATE synthetic_execution_authority SET intent=:intent"),
            {"intent": _wire(request.intent).decode()},
        )
    with pytest.raises(PersistenceError) as rejected:
        await commands.submit(request)
    assert rejected.value.code == DECISION_SOURCE_REJECTED
    outcome = await commands.outcome(request.command_id)
    assert outcome.disposition == DECISION_REVIEW_FAILED and judge.calls == 0
    assert outcome.failure_code == DECISION_SOURCE_REJECTED
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.receipts == history.deltas == ()
    assert history.commands[0].outcome == outcome
    assert history.commands[0].preparation is None
    assert history.commands[0].event_to_send is None


async def test_valid_information_request_keeps_unfinished_history_without_a_commit(
    store,
):
    from output_test_data import make_test_output
    from sop_evaluation_test_setup import evidence

    value = make_test_output(records=[evidence({})])
    commands, request, _, judge, state = await installed_case(store, value=value)
    assert request.intent.candidate.recommended_decision == "request_information"
    assert request.intent.candidate.mandatory_missing_information
    outcome = await commands.submit(request)
    assert outcome.disposition == DECISION_NOT_FINISHED and judge.calls == 1
    history = await read_decision_history(commands, state.run_id, state.incident_id)
    assert history.states == (state,) and history.receipts == history.deltas == ()
    assert history.commands[0].outcome == outcome
    prepared = history.commands[0].preparation
    assert prepared.acceptance.outcome == INFORMATION_REQUIRED
    assert prepared.assessment is prepared.delta is None
    assert history.commands[0].event_to_send is None
