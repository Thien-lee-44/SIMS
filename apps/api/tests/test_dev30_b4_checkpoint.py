"""Private B4 reservation/restart boundaries; no model or database execution."""

import asyncio
from dataclasses import replace

import pytest
from neutral_matrix_fixtures import matrix
from test_b4_workflow_installation import scenario_installation
from test_dev30_b4 import _REPO, selected

from incident_platform.agents.router import StateV1RoutingDeriver
from incident_platform.experiments.b4_native_scenario import run_b4_native_scenario
from incident_platform.experiments.b4_workflow_installation import b4_bridge_factory
from incident_platform.experiments.dev30_b4 import (
    Dev30B4AttemptIds,
    Dev30B4Batch,
    Dev30B4Cell,
    freeze_dev30_b4_batch,
)
from incident_platform.experiments.dev30_b4_checkpoint import OwnedDev30B4Producer
from incident_platform.experiments.dev30_catalog import Dev30Case
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.paired_execution import UncertainExecutionError


def fixture_batch(monkeypatch):
    arguments, _environment, _adapter, _storage = selected(monkeypatch)
    return freeze_dev30_b4_batch(_REPO, **arguments)


def attempt_ids(cell):
    key = cell.config.config_id
    return Dev30B4AttemptIds("run-" + key, "incident-" + key, "parent-" + key,
                            "ingestion-" + key, "workflow-" + key, "reference-" + key)


async def test_cancellation_keeps_reservation_and_resume_never_redispatches(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)
    calls = []

    async def cancelled(cell, ids):
        assert (tmp_path / "authority" / "00000000.commit").is_file()
        calls.append((cell, ids))
        raise asyncio.CancelledError

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=cancelled, ids_for=attempt_ids)
    with pytest.raises(asyncio.CancelledError):
        await owner.execute()
    original = owner.inspect()
    assert original.pending.ids == calls[0][1]
    assert original.completed == () and len(original.remaining_config_ids) == 30
    with pytest.raises(UncertainExecutionError, match="never redispatch"):
        await owner.execute()
    assert await owner.resume() == original
    assert len(calls) == 1


async def test_restart_uses_original_reconciler_ids_without_executor(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)

    async def interrupted(_cell, _ids):
        raise RuntimeError("owner artifacts not yet available")

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=interrupted, ids_for=attempt_ids)
    with pytest.raises(RuntimeError):
        await owner.execute()
    original = owner.inspect()
    seen = []

    async def reconcile(cell, ids):
        seen.append((cell, ids))
        return None

    async def forbidden(*_args):
        pytest.fail("reserved attempt must never be redispatched")

    restarted = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=forbidden, ids_for=attempt_ids,
        reconciler=reconcile)
    assert await restarted.resume() == original
    assert seen == [(batch.cells[0], original.pending.ids)]


async def test_changed_plan_cannot_reuse_original_reservation(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)

    async def interrupted(*_args):
        raise RuntimeError("interrupted")

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=interrupted, ids_for=attempt_ids)
    with pytest.raises(RuntimeError):
        await owner.execute()
    changed = replace(batch, cells=tuple(reversed(batch.cells)))
    restarted = OwnedDev30B4Producer(changed, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=interrupted, ids_for=attempt_ids)
    with pytest.raises(CheckpointConflictError, match="plan/chain"):
        restarted.inspect()


def test_unknown_partial_record_blocks_recovery(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)

    async def forbidden(*_args):
        pytest.fail("corrupt namespace must not invoke owner")

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=forbidden, ids_for=attempt_ids)
    (tmp_path / "authority" / ".00000000.partial").write_text("interrupted publication")
    with pytest.raises(CheckpointConflictError, match="partial"):
        owner.inspect()


async def test_abandoned_lock_is_not_stolen(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)

    async def forbidden(*_args):
        pytest.fail("uncertain writer must not invoke owner")

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=forbidden, ids_for=attempt_ids)
    (tmp_path / "authority" / ".coordinator.lock").write_bytes(b"")
    with pytest.raises(CheckpointConflictError, match="uncertain writer"):
        await owner.resume()


async def test_retries_are_not_invented_by_scheduler(monkeypatch, tmp_path):
    batch = fixture_batch(monkeypatch)

    async def forbidden(*_args):
        pytest.fail("unapproved retry must not invoke owner")

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=forbidden,
        ids_for=lambda cell: replace(attempt_ids(cell), retry_of_run_id="different-prior-run"))
    with pytest.raises(CheckpointConflictError, match="no inferred retry"):
        await owner.execute()
    assert owner.inspect().pending is None


async def test_original_native_archive_recovers_publication_gap_without_redispatch(monkeypatch, tmp_path):
    # This existing source1 engineering fixture exercises original B4 owners and
    # archive receipts only; it is not DEV30 source2 admission or model evidence.
    config, environment, adapter, _store, storage = scenario_installation(monkeypatch)
    _plan, scenario = matrix()
    cell = Dev30B4Cell("off", Dev30Case("fire_smoke", scenario), config)
    batch = Dev30B4Batch("off", config.reference_b3.batch_id,
                        (config.reference_b3.repetition_index,), (cell,))
    dispatches = []

    async def execute(original, ids):
        dispatches.append(ids)
        factory = b4_bridge_factory(original.config, environment, deriver=StateV1RoutingDeriver())

        async def build(context, session, trace):
            state = session.current_state
            storage.rows["incident_heads"] = [{"run_id": state.run_id,
                "incident_id": state.incident_id, "state_version": state.state_version}]
            return await factory(context, session, trace)

        return await run_b4_native_scenario(original.config, environment.common, build,
            run_id=ids.run_id, incident_id=ids.incident_id, trace_id=ids.trace_id,
            ingestion_trace_id=ids.ingestion_trace_id, workflow_id=ids.workflow_id)

    owner = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=execute, ids_for=attempt_ids)
    append = owner._append

    def interrupted_receipt(rows, reservation, digest):
        if digest is not None:
            raise OSError("synthetic receipt publication interruption")
        append(rows, reservation, digest)

    monkeypatch.setattr(owner, "_append", interrupted_receipt)
    with pytest.raises(OSError, match="publication interruption"):
        await owner.execute()
    pending = owner.inspect().pending
    assert pending is not None and (pending.directory / "manifest.json").is_file()

    async def forbidden(*_args):
        pytest.fail("published original attempt must not be redispatched or reconciled again")

    restarted = OwnedDev30B4Producer(batch, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", executor=forbidden, ids_for=attempt_ids,
        reconciler=forbidden)
    recovered = await restarted.resume()
    assert recovered.pending is None and recovered.blocked is None
    assert recovered.remaining_config_ids == () and len(recovered.completed) == 1
    assert recovered.completed[0].original.workflow_disposition == "policy_terminal"
    assert recovered.completed[0].original.usage.llm_calls.value == 0
    assert len(dispatches) == 1 and adapter.received == []
    assert restarted.inspect() == recovered
