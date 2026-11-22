"""Real PostgreSQL receipts across frozen publication and fresh-process inspection."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import Database
from incident_platform.experiments.durable_archive import DurableFileCheckpointStore
from incident_platform.experiments.paired_execution import (
    UncertainExecutionError,
    execute_frozen_batch,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes
from test_b2_execution import snapshot_id
from test_source_bound_batch_archive import env, plan


async def test_real_durable_batch_checkpoint_and_separate_process_inspection(
    database: Database, tmp_path: Path,
) -> None:
    frozen = plan()
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    checkpoints = DurableFileCheckpointStore(authority, store=database.store)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=bundles,
        b2_store=database.store,
    )
    assert len(adapter.received) == 2 and len(head.verified.attempts) == 2
    b1, b2 = head.verified.attempts
    assert b1.state_history is None and b1.record.final_state is None
    assert await database.store.current_state(b1.record.run_id, b1.record.incident_id) is None
    assert b2.state_history is not None
    actual = await database.store.current_state(b2.record.run_id, b2.record.incident_id)
    assert actual is not None and bind_incident_state(actual) == b2.record.final_state
    assert canonical_incident_state_bytes(actual) == canonical_incident_state_bytes(b2.state_history.current_state)
    root = await snapshot_id(database.store, b2.record.run_id)
    script = '''
import asyncio,json,os
from pathlib import Path
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.experiments.b2_durable import recover_b2_history
from incident_platform.experiments.durable_archive import DurableFileCheckpointStore,verify_durable_v3_export
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
from incident_platform.inference import FakeInferenceAdapter
from incident_platform.state.canonical import canonical_incident_state_bytes
from test_source_bound_batch_archive import env
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["ARCHIVE_TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        plan=FrozenExecutionPlan.model_validate_json(os.environ["ARCHIVE_TEST_PLAN"])
        checkpoints=DurableFileCheckpointStore(Path(os.environ["ARCHIVE_TEST_AUTHORITY"]),store=store)
        head=await checkpoints.latest(plan)
        verified=await verify_durable_v3_export(head.directory,store=store,expected_plan=plan)
        history=await recover_b2_history(store,snapshot_id=os.environ["ARCHIVE_TEST_SNAPSHOT"],
          target=verified.attempts[1].record.final_state)
        adapter=FakeInferenceAdapter([])
        unchanged=await execute_frozen_batch(plan,env(adapter),checkpoint_store=checkpoints,
          bundle_directory=Path(os.environ["ARCHIVE_TEST_BUNDLES"]),b2_store=store)
        assert unchanged.manifest_sha256==head.manifest_sha256 and not adapter.received
        print(json.dumps({"manifest":verified.manifest.model_dump(mode="json"),
          "digest":head.manifest_sha256,
          "state":canonical_incident_state_bytes(history.current_state).decode(),
          "runs":[a.record.model_dump(mode="json") for a in verified.attempts]}))
    finally:
        await store.close()
asyncio.run(main())
'''
    child_env = dict(
        os.environ, TEST_DATABASE_URL=database.url, ARCHIVE_TEST_SCHEMA=database.schema,
        ARCHIVE_TEST_PLAN=frozen.model_dump_json(exclude_unset=True), ARCHIVE_TEST_AUTHORITY=str(authority),
        ARCHIVE_TEST_BUNDLES=str(bundles), ARCHIVE_TEST_SNAPSHOT=root,
    )
    child = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", script], env=child_env,
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(child.stdout) == {
        "manifest": head.verified.manifest.model_dump(mode="json"),
        "digest": head.manifest_sha256,
        "state": canonical_incident_state_bytes(b2.state_history.current_state).decode(),
        "runs": [a.record.model_dump(mode="json") for a in head.verified.attempts],
    }


@pytest.mark.parametrize("outcome", ["unknown", "cancelled", "cleanup"])
async def test_real_durable_batch_keeps_uncertain_reservation(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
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
    frozen = plan()
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database.store)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else PersistenceError):
        await execute_frozen_batch(
            frozen, env(adapter), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database.store,
        )
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert len(head.verified.attempts) == 1 and len(adapter.received) == 1
    assert len(committed) == 1
    receipt = committed[0]
    assert await database.store.receipt(receipt.receipt_id) == receipt
    actual = await database.store.current_state(receipt.after.run_id, receipt.after.incident_id)
    assert actual is not None and bind_incident_state(actual) == receipt.after
    fresh = DurableFileCheckpointStore(tmp_path / "authority", store=database.store)
    with pytest.raises(UncertainExecutionError):
        await execute_frozen_batch(
            frozen, env(FakeInferenceAdapter([])), checkpoint_store=fresh,
            bundle_directory=tmp_path / "bundles", b2_store=database.store,
        )
    assert len(committed) == 1
    assert await fresh.latest(frozen) == head
