"""Check that saved PostgreSQL records match a batch reopened by another process."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import Database
from test_batch_archive_with_sources import env, plan
from test_single_agent_state_persistence import load_saved_state_id

from incident_platform.experiments.runs.paired_execution import (
    PAIRED_RESULT_DIRECTORY,
    UncertainExecutionError,
    run_paired_batch,
)
from incident_platform.experiments.storage.paired_archive import PAIRED_RESULT_KIND
from incident_platform.experiments.storage.publish_files import load_final_result
from incident_platform.experiments.storage.state_archive import (
    DurableFileCheckpointStore,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.errors import COMMIT_OUTCOME_UNKNOWN, STORAGE_CLEANUP_FAILED
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes


async def test_real_durable_batch_checkpoint_and_separate_process_inspection(
    database: Database, tmp_path: Path,
) -> None:
    plan_data = plan()
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    checkpoints = DurableFileCheckpointStore(authority, store=database.store)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])
    head = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=bundles,
        b2_store=database.store,
    )
    assert len(adapter.received) == 2 and len(head.verified.attempts) == 2
    result_directory = bundles / PAIRED_RESULT_DIRECTORY
    result_index = load_final_result(
        result_directory, expected_kind=PAIRED_RESULT_KIND, expected_entry="manifest.json",
    )
    assert result_index is not None and load_final_result(head.directory) is None
    assert all((result_directory / name).read_bytes() == (head.directory / name).read_bytes()
               for name in result_index.files)
    b1, b2 = head.verified.attempts
    assert b1.state_history is None and b1.record.final_state is None
    assert await database.store.current_state(b1.record.run_id, b1.record.incident_id) is None
    assert b2.state_history is not None
    actual = await database.store.current_state(b2.record.run_id, b2.record.incident_id)
    assert actual is not None and bind_incident_state(actual) == b2.record.final_state
    assert incident_state_json_bytes(actual) == incident_state_json_bytes(b2.state_history.current_state)
    root = await load_saved_state_id(database.store, b2.record.run_id)
    script = '''
import asyncio,json,os
from pathlib import Path
from sqlalchemy.ext.asyncio import create_async_engine
from incident_platform.persistence import PostgresStore
from incident_platform.experiments.runs.save_state_for_run import recover_b2_history
from incident_platform.experiments.storage.state_archive import DurableFileCheckpointStore,check_saved_state_results
from incident_platform.experiments.inputs.paired_plan import PairedRunPlan
from incident_platform.state.json_bytes import incident_state_json_bytes
async def main():
    engine=create_async_engine(os.environ["TEST_DATABASE_URL"],hide_parameters=True,
      connect_args={"server_settings":{"search_path":os.environ["ARCHIVE_TEST_SCHEMA"]}})
    store=PostgresStore(engine)
    try:
        plan=PairedRunPlan.model_validate_json(os.environ["ARCHIVE_TEST_PLAN"])
        checkpoints=DurableFileCheckpointStore(Path(os.environ["ARCHIVE_TEST_AUTHORITY"]),store=store)
        head=await checkpoints.latest(plan)
        verified=await check_saved_state_results(Path(os.environ["ARCHIVE_TEST_RESULT"]),
          store=store,expected_plan=plan)
        history=await recover_b2_history(store,saved_state_id=os.environ["ARCHIVE_TEST_SAVED_STATE"],
          target=verified.attempts[1].record.final_state)
        print(json.dumps({"manifest":verified.manifest.model_dump(mode="json"),
          "digest":head.manifest_sha256,
          "state":incident_state_json_bytes(history.current_state).decode(),
          "runs":[a.record.model_dump(mode="json") for a in verified.attempts]}))
    finally:
        await store.close()
asyncio.run(main())
'''
    child_env = dict(
        os.environ, TEST_DATABASE_URL=database.url, ARCHIVE_TEST_SCHEMA=database.schema,
        ARCHIVE_TEST_PLAN=plan_data.model_dump_json(exclude_unset=True), ARCHIVE_TEST_AUTHORITY=str(authority),
        ARCHIVE_TEST_RESULT=str(result_directory),
        ARCHIVE_TEST_SAVED_STATE=root,
    )
    child = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", script], env=child_env,
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(child.stdout) == {
        "manifest": head.verified.manifest.model_dump(mode="json"),
        "digest": head.manifest_sha256,
        "state": incident_state_json_bytes(b2.state_history.current_state).decode(),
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
            error.add_note(COMMIT_OUTCOME_UNKNOWN)
            raise error
        if outcome == "cleanup":
            raise PersistenceError(STORAGE_CLEANUP_FAILED, "database cleanup failed")
        raise CommitOutcomeUnknown()

    monkeypatch.setattr(database.store, "commit_delta", lose_ack)
    plan_data = plan()
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database.store)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    with pytest.raises(asyncio.CancelledError if outcome == "cancelled" else PersistenceError):
        await run_paired_batch(
            plan_data, env(adapter), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database.store,
        )
    head = await checkpoints.latest(plan_data)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert len(head.verified.attempts) == 1 and len(adapter.received) == 1
    assert len(committed) == 1
    receipt = committed[0]
    assert await database.store.receipt(receipt.receipt_id) == receipt
    actual = await database.store.current_state(receipt.after.run_id, receipt.after.incident_id)
    assert actual is not None and bind_incident_state(actual) == receipt.after
    reopened_store = DurableFileCheckpointStore(tmp_path / "authority", store=database.store)
    with pytest.raises(UncertainExecutionError):
        await run_paired_batch(
            plan_data, env(FakeInferenceAdapter([])), checkpoint_store=reopened_store,
            bundle_directory=tmp_path / "bundles", b2_store=database.store,
        )
    assert len(committed) == 1
    assert await reopened_store.latest(plan_data) == head
