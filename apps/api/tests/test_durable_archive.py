"""Owner-backed archive composition probes; not PostgreSQL execution evidence."""

import asyncio
import dataclasses
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_b2_durable_execution import MemoryStorageProbe
from test_source_bound_batch_archive import env, plan, rewrite

from incident_platform.experiments.durable_archive import (
    DurableFileCheckpointStore,
    verify_durable_v3_export,
)
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_archive import verify_v3_export
from incident_platform.experiments.paired_checkpoint import CommittedCheckpoint
from incident_platform.experiments.paired_execution import (
    UncertainExecutionError,
    execute_frozen_batch,
)
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.persistence import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.state.binding import bind_incident_state


async def completed(tmp_path: Path, store: MemoryStorageProbe | None = None) -> tuple[
    MemoryStorageProbe, DurableFileCheckpointStore, FakeInferenceAdapter,
    FrozenExecutionPlan, CommittedCheckpoint,
]:
    database = store or MemoryStorageProbe()
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])
    frozen = plan()
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=checkpoints,
        bundle_directory=tmp_path / "bundles", b2_store=database,
    )
    return database, checkpoints, adapter, frozen, head


async def test_durable_batch_archive_and_fresh_checkpoint_read(tmp_path: Path) -> None:
    database, _checkpoints, adapter, frozen, head = await completed(tmp_path)
    assert len(adapter.received) == 2
    assert len(head.verified.attempts) == 2
    assert head.verified.manifest.in_flight is None
    assert len(database.states) == 1
    b1, b2 = head.verified.attempts
    assert b1.record.configuration == "B1" and b1.state_history is None
    assert b2.record.configuration == "B2" and b2.state_history is not None
    assert len(database.receipts) == len(b2.state_history.accepted_deltas)
    assert bind_incident_state(next(iter(database.states.values()))) == b2.record.final_state
    verified = await verify_durable_v3_export(head.directory, store=database, expected_plan=frozen)
    assert verified == head.verified
    fresh = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    assert await fresh.latest(frozen) == head
    unchanged = await execute_frozen_batch(
        frozen, env(FakeInferenceAdapter([])), checkpoint_store=fresh,
        bundle_directory=tmp_path / "bundles", b2_store=database,
    )
    assert unchanged == head
    with pytest.raises(ExportIntegrityError, match="independent storage"):
        verify_v3_export(head.directory)


@pytest.mark.parametrize("fault", ["receipt_missing", "receipt_unavailable", "wrong_receipt"])
async def test_archive_requires_fresh_independent_receipts(tmp_path: Path, fault: str) -> None:
    database, checkpoints, _, frozen, head = await completed(tmp_path)
    assert await checkpoints.latest(frozen) == head
    if fault == "wrong_receipt":
        key, receipt = next(iter(database.receipts.items()))
        database.receipts[key] = dataclasses.replace(receipt, before=receipt.after)
    else:
        database.fault = fault
    with pytest.raises((ExportIntegrityError, PersistenceError)):
        await verify_durable_v3_export(head.directory, store=database, expected_plan=frozen)
    with pytest.raises((ExportIntegrityError, PersistenceError)):
        await checkpoints.latest(frozen)  # The same instance must reload, not reuse prior authority.
    with pytest.raises((ExportIntegrityError, PersistenceError)):
        await DurableFileCheckpointStore(tmp_path / "authority", store=database).latest(frozen)


@pytest.mark.parametrize("fault", [
    "initial_unknown", "evidence_unknown", "unknown_before", "unknown_after", "cancelled_after",
])
async def test_uncertain_durable_attempt_keeps_reservation_and_never_redispatches(
    tmp_path: Path, fault: str,
) -> None:
    database = MemoryStorageProbe(fault)
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    frozen = plan()
    with pytest.raises((CommitOutcomeUnknown, asyncio.CancelledError)):
        await execute_frozen_batch(
            frozen, env(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles", b2_store=database,
        )
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert len(head.verified.attempts) == 1
    assert head.verified.attempts[0].record.configuration == "B1"
    commands = database.commands
    with pytest.raises(UncertainExecutionError):
        await execute_frozen_batch(
            frozen, env(FakeInferenceAdapter([])), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database,
        )
    assert database.commands == commands
    assert await checkpoints.latest(frozen) == head


async def test_mismatched_composition_rejects_before_reservation(tmp_path: Path) -> None:
    database = MemoryStorageProbe()
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    with pytest.raises(ExportIntegrityError, match="matching installed"):
        await execute_frozen_batch(
            plan(), env(FakeInferenceAdapter([])), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=MemoryStorageProbe(),
        )
    assert list((tmp_path / "authority").iterdir()) == []
    assert database.touched == 0


@pytest.mark.parametrize("cancelled", [False, True])
async def test_publication_failure_does_not_clear_durable_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancelled: bool,
) -> None:
    from incident_platform.experiments import paired_execution

    original = paired_execution.write_durable_v3_export
    failure = asyncio.CancelledError() if cancelled else OSError("publication unavailable")

    async def fail_completed_b2(*args: object, **kwargs: object) -> object:
        actual = kwargs["attempts"]
        if len(actual) == 2:
            raise failure
        return await original(*args, **kwargs)

    monkeypatch.setattr(paired_execution, "write_durable_v3_export", fail_completed_b2)
    database = MemoryStorageProbe()
    checkpoints = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    adapter = FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])
    frozen = plan()
    with pytest.raises(type(failure)) as caught:
        await execute_frozen_batch(
            frozen, env(adapter), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database,
        )
    assert caught.value is failure
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert len(head.verified.attempts) == 1 and len(adapter.received) == 2
    assert len(database.receipts) > 0
    assert not (tmp_path / "bundles" / "checkpoint-00000004").exists()
    with pytest.raises(UncertainExecutionError):
        await execute_frozen_batch(
            frozen, env(FakeInferenceAdapter([])), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database,
        )


async def test_completed_checkpoint_continues_only_untouched_attempts(tmp_path: Path) -> None:
    database = MemoryStorageProbe()

    class StopAfterConfirmedB1(DurableFileCheckpointStore):
        async def commit(
            self, directory: Path, *, plan: FrozenExecutionPlan,
            parent: CommittedCheckpoint | None,
        ) -> CommittedCheckpoint:
            committed = await super().commit(directory, plan=plan, parent=parent)
            if len(committed.verified.attempts) == 1 and committed.verified.manifest.in_flight is None:
                raise asyncio.CancelledError()
            return committed

    checkpoints = StopAfterConfirmedB1(tmp_path / "authority", store=database)
    first = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    frozen = plan()
    with pytest.raises(asyncio.CancelledError):
        await execute_frozen_batch(
            frozen, env(first), checkpoint_store=checkpoints,
            bundle_directory=tmp_path / "bundles", b2_store=database,
        )
    confirmed = await checkpoints.latest(frozen)
    assert confirmed is not None and confirmed.verified.manifest.in_flight is None
    assert len(first.received) == 1 and database.touched == 0 and database.states == {}
    second = FakeInferenceAdapter([FakeReply(completion_text="{}")])
    fresh = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    final = await execute_frozen_batch(
        frozen, env(second), checkpoint_store=fresh,
        bundle_directory=tmp_path / "bundles", b2_store=database,
    )
    assert len(second.received) == 1
    assert final.verified.attempts[:1] == confirmed.verified.attempts
    assert len(final.verified.attempts) == 2 and final.verified.manifest.in_flight is None
    assert len(database.states) == 1


async def test_cancelled_receipt_lookup_releases_checkpoint_lock(tmp_path: Path) -> None:
    database, _, _, frozen, head = await completed(tmp_path)
    original = database.receipt

    async def cancel(receipt_id: str) -> None:
        raise asyncio.CancelledError()

    database.receipt = cancel
    fresh = DurableFileCheckpointStore(tmp_path / "authority", store=database)
    with pytest.raises(asyncio.CancelledError):
        await fresh.latest(frozen)
    assert not (tmp_path / "authority" / ".coordinator.lock").exists()
    database.receipt = original
    assert await fresh.latest(frozen) == head


async def test_rehashed_forged_claim_cannot_authorize_archive(tmp_path: Path) -> None:
    import json

    database, _, _, frozen, head = await completed(tmp_path)
    attempt = head.verified.attempts[1]
    path = attempt.record.artifact_refs.trace
    document = json.loads((head.directory / path).read_bytes())
    finish = next(e for e in document["events"] if e["details"].get("result", {}).get(
        "commitment", {}).get("status") == "receipt")
    finish["details"]["result"]["commitment"]["receipt_id"] = "caller-created-receipt"
    rewrite(head.directory, path, document)
    with pytest.raises(ExportIntegrityError, match="installed owner"):
        await verify_durable_v3_export(head.directory, store=database, expected_plan=frozen)


async def test_source_owners_are_required_through_async_archive_and_checkpoint(tmp_path: Path) -> None:
    from test_b1_pilot_runner import CATALOG, ORIGIN
    from test_source_bound_batch_archive import write_bundle
    from test_source_history_archive import source_attempt

    from incident_platform.experiments.durable_archive import write_durable_v3_export
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt

    frozen, attempt, dependencies, _sources, _dt = await source_attempt("both")
    database = MemoryStorageProbe()
    checkpoints = DurableFileCheckpointStore(
        tmp_path / "authority", store=database, source_dependencies=dependencies,
    )
    write_bundle(tmp_path / "empty", frozen)
    head = await checkpoints.commit(tmp_path / "empty", plan=frozen, parent=None)
    write_bundle(
        tmp_path / "reserved", frozen, checkpoint_sequence=1,
        parent_manifest_sha256=head.manifest_sha256,
        in_flight=ReservedAttempt(
            run_id=attempt.record.run_id, trace_id=attempt.record.trace_id,
            config_id=attempt.record.config_id, retry_of_run_id=None, usage=_unknown_usage(),
        ),
    )
    head = await checkpoints.commit(tmp_path / "reserved", plan=frozen, parent=head)
    kwargs = {
        "store": database, "plan": frozen, "catalog": CATALOG, "attempts": (attempt,),
        "export_id": "source-test", "created_at": ORIGIN.isoformat(), "checkpoint_sequence": 2,
        "parent_manifest_sha256": head.manifest_sha256,
    }
    with pytest.raises(ExportIntegrityError, match="independent application"):
        await write_durable_v3_export(tmp_path / "missing", **kwargs)
    await write_durable_v3_export(tmp_path / "source", **kwargs, source_dependencies=dependencies)
    committed = await checkpoints.commit(tmp_path / "source", plan=frozen, parent=head)
    assert await checkpoints.latest(frozen) == committed
    with pytest.raises(ExportIntegrityError, match="independent application"):
        await DurableFileCheckpointStore(tmp_path / "authority", store=database).latest(frozen)
    continued = await execute_frozen_batch(
        frozen, env(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
        checkpoint_store=checkpoints, bundle_directory=tmp_path / "continued",
        source_dependencies=dependencies, b2_store=database,
    )
    assert len(continued.verified.attempts) == 2
    assert continued.verified.attempts[0] == committed.verified.attempts[0]
    assert database.touched == 0 and database.receipts == {}  # Only untouched B1 executes.


async def test_cumulative_checkpoints_resolve_each_receipt_once_per_locked_operation(
    tmp_path: Path,
) -> None:
    class CountingOwner(MemoryStorageProbe):
        def __init__(self) -> None:
            super().__init__()
            self.lookups: list[str] = []

        async def receipt(self, receipt_id: str) -> StateCommitReceipt | None:
            self.lookups.append(receipt_id)
            return await super().receipt(receipt_id)

    database = CountingOwner()
    observed_commits: list[Counter[str]] = []

    class CountingCheckpoints(DurableFileCheckpointStore):
        async def commit(
            self, directory: Path, *, plan: FrozenExecutionPlan,
            parent: CommittedCheckpoint | None,
        ) -> CommittedCheckpoint:
            start = len(database.lookups)
            head = await super().commit(directory, plan=plan, parent=parent)
            counts = Counter(database.lookups[start:])
            # Includes the proposed bundle, even when it repeats claims already
            # present in multiple independently verified historical checkpoints.
            assert counts == Counter({receipt_id: 1 for receipt_id in database.receipts})
            observed_commits.append(counts)
            return head

    frozen = plan(repetitions=3)
    checkpoints = CountingCheckpoints(tmp_path / "authority", store=database)
    head = await execute_frozen_batch(
        frozen, env(FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(6)])),
        checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles", b2_store=database,
    )
    assert len(head.verified.attempts) == 6 and len(database.receipts) == 12
    assert len(observed_commits) == 13
    expected = Counter({receipt_id: 1 for receipt_id in database.receipts})
    for _ in range(2):
        start = len(database.lookups)
        assert await checkpoints.latest(frozen) == head
        assert Counter(database.lookups[start:]) == expected


def test_separate_process_plan_transport_preserves_absent_and_null() -> None:
    frozen = plan()
    # Match the PostgreSQL child transport: generic dumping inserts absent
    # optional fields as null, which the exact inference contract must reject.
    with pytest.raises(ValidationError, match="CONTRACT_VIOLATIONS"):
        FrozenExecutionPlan.model_validate_json(frozen.model_dump_json())
    transport = frozen.model_dump_json(exclude_unset=True)
    expected = frozen.model_dump(mode="json", exclude_unset=True)
    assert "seed_policy" not in expected["pilot_plan"]["common_factors"]["inference"]
    assert expected["pilot_plan"]["seeds"] == [None]
    child = subprocess.run(
        [sys.executable, "-c", """
import os
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
plan = FrozenExecutionPlan.model_validate_json(os.environ["ARCHIVE_TEST_PLAN"])
print(plan.model_dump_json(exclude_unset=True))
"""],
        env=dict(os.environ, ARCHIVE_TEST_PLAN=transport), capture_output=True,
        text=True, timeout=30, check=True,
    )
    assert json.loads(child.stdout) == expected
    assert FrozenExecutionPlan.model_validate_json(child.stdout) == frozen
