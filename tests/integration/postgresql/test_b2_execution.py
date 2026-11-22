"""Actual B2 runner/PostgreSQL composition and separate-interpreter read-only recovery."""

import asyncio
import json
import os
import subprocess
import sys

import pytest
from conftest import Database
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.b2_durable import recover_b2_history
from incident_platform.experiments.paired_runner import (
    InMemoryAttemptLogV3,
    run_attempt_v3,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence import (
    CommitOutcomeUnknown,
    PersistenceError,
    PostgresStore,
)
from incident_platform.persistence.schema import state_snapshots
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.delta import dump_state_delta
from sqlalchemy import select
from test_b1_pilot_runner import environment
from test_source_bound_batch_runner import TRACE_LIMITS, configuration


async def snapshot_id(store: PostgresStore, run_id: str) -> str:
    async with store.engine.connect() as connection:
        return str((await connection.execute(
            select(state_snapshots.c.snapshot_id).where(state_snapshots.c.run_id == run_id)
        )).scalar_one())


async def test_real_b2_commit_and_separate_process_recovery(database: Database) -> None:
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    attempt = await run_attempt_v3(configuration("B2", "duplicate"), environment(adapter),
                                   InMemoryAttemptLogV3(), trace_limits=TRACE_LIMITS,
                                   b2_store=database.store)
    history = attempt.state_history
    assert history is not None and attempt.record.execution_status == "completed"
    actual = await database.store.current_state(attempt.record.run_id, attempt.record.incident_id)
    assert actual is not None
    # IncidentState contract §4 declares evidence_refs (and other named paths)
    # semantic sets: database JCS order is not Python tuple equality.
    assert canonical_incident_state_bytes(actual) == canonical_incident_state_bytes(history.current_state)
    assert bind_incident_state(actual) == history.final_binding
    initial_id = await snapshot_id(database.store, attempt.record.run_id)
    recovered = await recover_b2_history(database.store, snapshot_id=initial_id,
                                         target=history.final_binding)
    assert canonical_incident_state_bytes(recovered.initial_state) == canonical_incident_state_bytes(history.initial_state)
    assert canonical_incident_state_bytes(recovered.current_state) == canonical_incident_state_bytes(history.current_state)
    assert recovered.accepted_deltas == history.accepted_deltas
    assert recovered.final_binding == history.final_binding
    assert recovered.canonical_evidence_records == history.canonical_evidence_records
    assert recovered.verified_dt_contexts == history.verified_dt_contexts == ()
    assert recovered.verified_sop_evaluations == history.verified_sop_evaluations == ()
    script = '''
import asyncio,json,os
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.experiments.b2_durable import recover_b2_history
from incident_platform.state.binding import StateBinding
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.delta import dump_state_delta
from incident_platform.evidence.loader import dump_evidence
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["B2_TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        target=StateBinding.model_validate_json(os.environ["B2_TEST_TARGET"])
        history=await recover_b2_history(store,snapshot_id=os.environ["B2_TEST_SNAPSHOT"],target=target)
        print(json.dumps({"binding":history.final_binding.model_dump(mode="json"),
          "initial":canonical_incident_state_bytes(history.initial_state).decode(),
          "current":canonical_incident_state_bytes(history.current_state).decode(),
          "deltas":[dump_state_delta(d) for d in history.accepted_deltas],
          "evidence":[dump_evidence(e) for e in history.canonical_evidence_records]}))
    finally:
        await store.close()
asyncio.run(main())
'''
    child_env = dict(os.environ, TEST_DATABASE_URL=database.url, B2_TEST_SCHEMA=database.schema,
                     B2_TEST_TARGET=history.final_binding.model_dump_json(), B2_TEST_SNAPSHOT=initial_id)
    process = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", script],
                                      env=child_env, capture_output=True, text=True, timeout=30,
                                      check=True)
    result = json.loads(process.stdout)
    assert result == {
        "binding": history.final_binding.model_dump(mode="json"),
        "initial": canonical_incident_state_bytes(history.initial_state).decode(),
        "current": canonical_incident_state_bytes(history.current_state).decode(),
        "deltas": [dump_state_delta(d) for d in history.accepted_deltas],
        "evidence": [dump_evidence(e) for e in history.canonical_evidence_records],
    }
    assert len(adapter.received) == 1


@pytest.mark.parametrize("outcome", ["unknown", "cancelled", "cleanup"])
async def test_actual_commit_then_lost_ack_retains_state_without_inference(
    database: Database, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    original = database.store.commit_delta
    committed = []

    async def lose_ack(*args: object, **kwargs: object) -> object:
        receipt = await original(*args, **kwargs)
        committed.append(receipt)
        if outcome == "cancelled":
            error = asyncio.CancelledError()
            error.add_note("COMMIT_OUTCOME_UNKNOWN")
            raise error
        if outcome == "cleanup":
            raise PersistenceError("STORAGE_CLEANUP_FAILED", "database cleanup failed")
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(database.store, "commit_delta", lose_ack)
    adapter, log = FakeInferenceAdapter([]), InMemoryAttemptLogV3()
    with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else PersistenceError) as caught:
        await run_attempt_v3(configuration(), environment(adapter), log,
                             trace_limits=TRACE_LIMITS, b2_store=database.store)
    if outcome != "cancelled":
        assert caught.value.code == (
            "STORAGE_CLEANUP_FAILED" if outcome == "cleanup" else "COMMIT_OUTCOME_UNKNOWN"
        )
    assert len(committed) == 1 and adapter.received == [] and log.attempts == ()
    receipt = committed[0]
    assert await database.store.receipt(receipt.receipt_id) == receipt
    state = await database.store.current_state(receipt.after.run_id, receipt.after.incident_id)
    assert state is not None and bind_incident_state(state) == receipt.after
    recovered = await recover_b2_history(database.store,
        snapshot_id=await snapshot_id(database.store, receipt.after.run_id), target=receipt.after)
    assert recovered.accepted_deltas == (receipt.delta,)
