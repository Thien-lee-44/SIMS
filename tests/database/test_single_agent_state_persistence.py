"""Actual B2 runner/PostgreSQL composition and separate-interpreter read-only recovery."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from sqlalchemy import select
from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_raw_evidence_runs import environment

from incident_platform.contracts.baselines import B2
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.runs.paired_runner import (
    PairedAttemptLog,
    run_paired_attempt,
)
from incident_platform.experiments.runs.save_state_for_run import recover_b2_history
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
)
from incident_platform.persistence.errors import COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED
from incident_platform.persistence.schema import saved_incident_states
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import dump_state_delta
from incident_platform.state.json_bytes import incident_state_json_bytes


async def load_saved_state_id(store: PostgresStore, run_id: str) -> str:
    async with store.engine.connect() as connection:
        return str((await connection.execute(
            select(saved_incident_states.c.saved_state_id).where(saved_incident_states.c.run_id == run_id)
        )).scalar_one())


async def test_new_process_rebuilds_state_from_committed_run(database: Database) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    attempt = await run_paired_attempt(configuration(B2, "duplicate"), environment(adapter),
                                   PairedAttemptLog(), trace_limits=TRACE_LIMITS,
                                   b2_store=database.store)
    history = attempt.state_history
    assert history is not None and attempt.record.execution_status == RUN_COMPLETED
    actual = await database.store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert actual is not None
    # IncidentState contract  declares evidence_refs (and other named paths)
    # semantic sets: database JCS order is not Python tuple equality.
    assert incident_state_json_bytes(actual) == incident_state_json_bytes(history.current_state)
    assert bind_incident_state(actual) == history.final_binding
    initial_id = await load_saved_state_id(database.store, attempt.record.run_id)
    recovered = await recover_b2_history(database.store, saved_state_id=initial_id,
                                         target=history.final_binding)
    assert incident_state_json_bytes(recovered.initial_state) == incident_state_json_bytes(history.initial_state)
    assert incident_state_json_bytes(recovered.current_state) == incident_state_json_bytes(history.current_state)
    assert recovered.accepted_deltas == history.accepted_deltas
    assert recovered.final_binding == history.final_binding
    assert recovered.stored_evidence_records == history.stored_evidence_records
    assert recovered.verified_dt_contexts == history.verified_dt_contexts == ()
    assert recovered.verified_sop_evaluations == history.verified_sop_evaluations == ()
    script = '''
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.experiments.runs.save_state_for_run import recover_b2_history
from incident_platform.state.binding import StateBinding
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.delta import dump_state_delta
from incident_platform.evidence.loader import dump_evidence
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["B2_TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        target=StateBinding.model_validate_json(os.environ["B2_TEST_TARGET"])
        history=await recover_b2_history(store,saved_state_id=os.environ["B2_TEST_SAVED_STATE"],target=target)
        print(json.dumps({"binding":history.final_binding.model_dump(mode="json"),
          "initial":incident_state_json_bytes(history.initial_state).decode(),
          "current":incident_state_json_bytes(history.current_state).decode(),
          "deltas":[dump_state_delta(d) for d in history.accepted_deltas],
          "evidence":[dump_evidence(e) for e in history.stored_evidence_records]}))
    finally:
        await store.close()
asyncio.run(main())
'''
    child_env = dict(os.environ, TEST_DATABASE_URL=database.url, B2_TEST_SCHEMA=database.schema,
                     B2_TEST_TARGET=history.final_binding.model_dump_json(), B2_TEST_SAVED_STATE=initial_id)
    process = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", script],
                                      env=child_env, capture_output=True, text=True, timeout=30,
                                      check=True)
    result = json.loads(process.stdout)
    assert result == {
        "binding": history.final_binding.model_dump(mode="json"),
        "initial": incident_state_json_bytes(history.initial_state).decode(),
        "current": incident_state_json_bytes(history.current_state).decode(),
        "deltas": [dump_state_delta(d) for d in history.accepted_deltas],
        "evidence": [dump_evidence(e) for e in history.stored_evidence_records],
    }
    assert len(adapter.received) == 1


@pytest.mark.parametrize("outcome", ["unknown", "cancelled", "cleanup"])
async def test_missing_commit_reply_keeps_saved_state_without_a_model_call(
    database: Database, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    original = database.store.commit_delta
    committed = []

    async def lose_ack(*args: object, **kwargs: object) -> object:
        receipt = await original(*args, **kwargs)
        committed.append(receipt)
        if outcome == "cancelled":
            error = asyncio.CancelledError()
            error.add_note(COMMIT_OUTCOME_UNKNOWN)
            raise error
        if outcome == "cleanup":
            raise PersistenceError(STORAGE_CLEANUP_FAILED, "database cleanup failed")
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(database.store, "commit_delta", lose_ack)
    adapter, log = FakeInferenceAdapter([]), PairedAttemptLog()
    with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else PersistenceError) as caught:
        await run_paired_attempt(configuration(), environment(adapter), log,
                             trace_limits=TRACE_LIMITS, b2_store=database.store)
    if outcome != "cancelled":
        assert caught.value.code == (
            STORAGE_CLEANUP_FAILED if outcome == "cleanup" else COMMIT_OUTCOME_UNKNOWN
        )
    assert len(committed) == 1 and adapter.received == [] and log.attempts == ()
    receipt = committed[0]
    assert await database.store.receipt(receipt.receipt_id) == receipt
    state = await database.store.current_state(receipt.after.run_id, receipt.after.incident_id)
    assert state is not None and bind_incident_state(state) == receipt.after
    recovered = await recover_b2_history(database.store,
        saved_state_id=await load_saved_state_id(database.store, receipt.after.run_id), target=receipt.after)
    assert recovered.accepted_deltas == (receipt.delta,)
