"""Executable simulated B1/B2 acceptance through frozen archive/checkpoint composition."""

from pathlib import Path

import pytest
from test_pinned_output_acceptance import Adapter, Assessor, binding, bundle, limits
from test_source_bound_batch_archive import env, plan

from incident_platform.experiments.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    verify_acceptance_export,
)
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_archive import verify_v3_export
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
from incident_platform.experiments.records import FactorReference
from incident_platform.output.policy import acceptance_policy_version


def acceptance_plan(policy=None) -> FrozenExecutionPlan:
    doc = plan().model_dump(mode="python", exclude_unset=True)
    common = doc["pilot_plan"]["common_factors"]
    common["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_version(policy or bundle()),
    ).model_dump()
    common["output"] = FactorReference.resolved("structured_output", "2.0.0").model_dump()
    doc["trace_limits"] = limits()
    return FrozenExecutionPlan.model_validate(doc)


async def test_simulated_frozen_batch_resume_and_fresh_archive_check(tmp_path: Path) -> None:
    frozen, adapter, assessor = acceptance_plan(), Adapter(), Assessor()
    acceptance = binding(assessor)
    store = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=store, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert len(adapter.received) == 2
    assert len(head.verified.attempts) == 2
    assert [a.record.configuration for a in head.verified.attempts] == ["B1", "B2"]
    assert head.verified.attempts[0].state_history is None
    assert all(a.record.execution_status == "completed" for a in head.verified.attempts)
    assert all(a.record.usage.agent_calls.value == 1 for a in head.verified.attempts)
    with pytest.raises(ExportIntegrityError, match="companion"):
        verify_v3_export(head.directory, expected_plan=frozen)
    before = len(assessor.calls)
    verified = await verify_acceptance_export(head.directory, acceptance=acceptance, expected_plan=frozen)
    assert len(assessor.calls) == before + 2
    assert verified.attempts == head.verified.attempts
    restarted = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    resumed = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=restarted, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert resumed.sequence == head.sequence and len(adapter.received) == 2
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="fresh acceptance"):
        await verify_acceptance_export(head.directory, acceptance=acceptance, expected_plan=frozen)


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
async def test_checkpoint_reassessment_once_per_exact_attempt_per_operation(
    tmp_path: Path, durable: bool, invalid: bool,
) -> None:
    from test_b2_durable_execution import MemoryStorageProbe
    database = MemoryStorageProbe() if durable else None
    assessor, adapter = Assessor(), Adapter(invalid=invalid)
    acceptance, frozen = binding(assessor), acceptance_plan()
    checkpoints = AcceptanceFileCheckpointStore(
        tmp_path / "authority", acceptance=acceptance, store=database,
    )
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance, b2_store=database,
    )
    before = len(assessor.calls)
    assert await checkpoints.latest(frozen) == head
    assert len(assessor.calls) == before + (0 if invalid else 2)
    if invalid:
        assert all(a.record.failure_class == "invalid_output" for a in head.verified.attempts)
    if database is not None:
        database.receipts.clear()
        with pytest.raises(ExportIntegrityError, match="receipt"):
            await checkpoints.latest(frozen)


@pytest.mark.parametrize("mutation", ["scope", "policy", "context", "judgment", "trace", "result"])
async def test_rehashed_acceptance_tamper_cannot_authorize_output(
    tmp_path: Path, mutation: str,
) -> None:
    import json

    from test_source_bound_batch_archive import rewrite

    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.experiments.acceptance_archive import write_acceptance_export
    frozen, adapter, acceptance = acceptance_plan(), Adapter(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    copied = tmp_path / "copied"
    await write_acceptance_export(
        copied, acceptance=acceptance, plan=frozen, catalog=env(adapter).catalog,
        attempts=head.verified.attempts, export_id="copy", created_at="2026-01-01T00:00:00Z",
    )
    own = f"runs/{head.verified.attempts[0].record.run_id}/"
    path = own + ("trace.json" if mutation == "trace" else "acceptance.json")
    doc = json.loads((copied / path).read_bytes())
    if mutation == "scope":
        doc["run_id"] = "other-run"
    elif mutation == "policy":
        doc["bundle"]["assessor"]["settings"]["fixture"] = "changed"
    elif mutation == "context":
        doc["context"]["counts"]["agent_call_count"] += 1
    elif mutation == "judgment":
        doc["result"]["verification"]["judgments"][0]["reason"] = "forged reason"
    elif mutation == "result":
        doc["result"] = None
    else:
        for event in doc["events"]:
            if event["details"]["operation"]["kind"] == "verification":
                event["details"]["operation"]["verifier_version"] = "forged"
    rewrite(copied, path, doc)
    with pytest.raises((ExportIntegrityError, ArtifactRejectedError)):
        await verify_acceptance_export(copied, acceptance=acceptance, expected_plan=frozen)


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_assessment_retained_without_reassessment_or_redispatch(
    tmp_path: Path, cancel: bool,
) -> None:
    import asyncio

    from incident_platform.experiments.full_acceptance import FullAcceptanceDependencyError
    class Broken(Assessor):
        async def assess(self, claims):
            self.calls.append(claims)
            if cancel:
                raise asyncio.CancelledError("original cancelled")
            raise RuntimeError("private dependency failure")
    assessor, adapter, frozen = Broken(), Adapter(), acceptance_plan()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(asyncio.CancelledError if cancel else FullAcceptanceDependencyError):
        await execute_frozen_batch(
            frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert len(adapter.received) == len(assessor.calls) == 1
    head = await checkpoints.latest(frozen)
    assert head is not None and len(head.verified.attempts) == 1
    assert len(assessor.calls) == 1
    assert head.verified.attempts[0].acceptance.result.outcome == ("cancelled" if cancel else "failed")


@pytest.mark.parametrize("cancel", [False, True])
async def test_fresh_assessment_cannot_swallow_timeout_or_external_cancellation(
    tmp_path: Path, cancel: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from dataclasses import replace
    from types import SimpleNamespace

    import incident_platform.experiments.acceptance_revalidation as revalidation
    policy = bundle().model_copy(update={"assessor_timeout_ms": 1000})
    acceptance, frozen = binding(policy=policy), acceptance_plan(policy)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await execute_frozen_batch(
        frozen, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    class Late(Assessor):
        async def assess(self, claims):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            try:
                return await super().assess(claims)
            finally:
                finished.set()
    late = replace(acceptance, assessor=Late())
    timeouts: list[asyncio.Timeout] = []

    def controlled_timeout(delay: float) -> asyncio.Timeout:
        assert delay == policy.assessor_timeout_ms / 1000 == 1.0
        scope = asyncio.timeout(delay)
        timeouts.append(scope)
        return scope

    # Only the fault phase controls expiry. Setup uses the same frozen 1000 ms
    # policy normally; no arbitrary 10 ms scheduling deadline can fail setup first.
    with monkeypatch.context() as patch:
        if not cancel:
            patch.setattr(revalidation, "asyncio", SimpleNamespace(
                ensure_future=asyncio.ensure_future, shield=asyncio.shield,
                timeout=controlled_timeout,
            ))
        operation = asyncio.create_task(verify_acceptance_export(head.directory, acceptance=late))
        await entered.wait()
        if cancel:
            operation.cancel("original interruption")
        else:
            assert len(timeouts) == 1
            timeouts[0].reschedule(asyncio.get_running_loop().time())
        try:
            with pytest.raises(asyncio.CancelledError if cancel else ExportIntegrityError) as error:
                await asyncio.wait_for(operation, timeout=0.5)
            if cancel:
                assert str(error.value) == "original interruption"
            else:
                assert timeouts[0].expired()
        finally:
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=0.5)
    # Original implementation is restored before fresh checkpoint verification.
    assert await checkpoints.latest(frozen) == head


async def test_reassessment_mutation_does_not_commit_changed_checkpoint(tmp_path: Path) -> None:
    from dataclasses import replace
    frozen, acceptance = acceptance_plan(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await execute_frozen_batch(
        frozen, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    target = head.directory.parent / "checkpoint-00000002"
    class Mutating(Assessor):
        async def assess(self, claims):
            (target / "unregistered.txt").write_text("added during callback")
            return await super().assess(claims)
    changed = AcceptanceFileCheckpointStore(
        tmp_path / "authority", acceptance=replace(acceptance, assessor=Mutating()),
    )
    with pytest.raises(ExportIntegrityError, match="checkpoint changed"):
        await changed.latest(frozen)
    (target / "unregistered.txt").unlink()
    assert await checkpoints.latest(frozen) == head


async def test_raw_b1_batch_archive_never_constructs_state(tmp_path: Path, monkeypatch) -> None:
    frozen = acceptance_plan()
    frozen = frozen.model_copy(update={"inputs": frozen.inputs[:1]})
    def forbidden(*args, **kwargs):
        raise AssertionError("raw B1 cannot construct/bind State")
    monkeypatch.setattr("incident_platform.experiments.full_acceptance.bind_incident_state", forbidden)
    monkeypatch.setattr("incident_platform.experiments.paired_runner.B2StateSession", forbidden)
    acceptance = binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await execute_frozen_batch(
        frozen, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert len(head.verified.attempts) == 1
    assert head.verified.attempts[0].state_history is None
    assert not any("/state/" in path for path in head.verified.content)
    assert await checkpoints.latest(frozen) == head


async def test_disagreement_retains_original_observation_without_committing_or_retrying(tmp_path: Path) -> None:
    import json

    from incident_platform.experiments.paired_execution import UncertainExecutionError
    class Changing(Assessor):
        async def assess(self, claims):
            if self.calls:
                self.status = "unsupported"
            return await super().assess(claims)
    assessor, adapter, frozen = Changing(), Adapter(), acceptance_plan()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(ExportIntegrityError, match="fresh acceptance"):
        await execute_frozen_batch(
            frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    quarantined = tmp_path / "bundles" / "checkpoint-00000002.unaccepted"
    assert quarantined.is_dir()
    original = json.loads(next(quarantined.glob("runs/*/acceptance.json")).read_bytes())
    assert all(j["status"] == "supported" for j in original["result"]["verification"]["judgments"])
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    with pytest.raises(UncertainExecutionError):
        await execute_frozen_batch(
            frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert len(adapter.received) == 1


@pytest.mark.parametrize("collision", [False, True])
async def test_cancelled_publication_preserves_original_and_never_overwrites_quarantine(
    tmp_path: Path, collision: bool,
) -> None:
    import asyncio
    entered = asyncio.Event()
    class Pauses(Assessor):
        async def assess(self, claims):
            if self.calls:
                entered.set()
                await asyncio.Future()
            return await super().assess(claims)
    frozen, adapter, assessor = acceptance_plan(), Adapter(), Pauses()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    quarantined = tmp_path / "bundles" / "checkpoint-00000002.unaccepted"
    if collision:
        quarantined.mkdir(parents=True)
        (quarantined / "existing.txt").write_text("do not overwrite")
    task = asyncio.create_task(execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    ))
    await entered.wait()
    task.cancel("original interruption")
    with pytest.raises(asyncio.CancelledError, match="original interruption") as error:
        await task
    assert quarantined.is_dir()
    if collision:
        assert list(quarantined.iterdir()) == [quarantined / "existing.txt"]
        assert (quarantined / "existing.txt").read_text() == "do not overwrite"
        assert "retention failed" in str(error.value.__notes__)
    else:
        assert list(quarantined.glob("runs/*/acceptance.json"))
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert not head.verified.attempts and len(adapter.received) == 1


async def test_cancellation_after_archive_rename_does_not_commit_checkpoint(
    tmp_path: Path, monkeypatch,
) -> None:
    import asyncio

    import incident_platform.experiments.acceptance_archive as archive
    original = archive._publish
    def interrupted(directory, files, verify):
        original(directory, files, verify)
        if directory.name == "checkpoint-00000002":
            raise asyncio.CancelledError("after rename")
    monkeypatch.setattr(archive, "_publish", interrupted)
    frozen, acceptance = acceptance_plan(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(asyncio.CancelledError, match="after rename"):
        await execute_frozen_batch(
            frozen, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert list((tmp_path / "bundles" / "checkpoint-00000002").glob("runs/*/acceptance.json"))
    head = await checkpoints.latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert not head.verified.attempts
