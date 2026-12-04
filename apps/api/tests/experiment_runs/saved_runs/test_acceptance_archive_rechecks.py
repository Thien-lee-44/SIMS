"""Check saved B1 and B2 output reviews with test replies."""

from pathlib import Path

import pytest
from test_batch_archive_with_sources import env, plan
from test_output_acceptance_with_run_settings import Adapter, Assessor, binding, bundle, limits

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED
from incident_platform.experiments.inputs.paired_plan import PairedRunPlan
from incident_platform.experiments.runs.paired_execution import run_paired_batch
from incident_platform.experiments.storage.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    verify_acceptance_export,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import check_saved_paired_runs
from incident_platform.experiments.storage.run_records import RUN_COMPLETED, FactorReference
from incident_platform.output.acceptance import ACCEPTANCE_CANCELLED, ACCEPTANCE_FAILED
from incident_platform.output.policy import acceptance_policy_hash


def acceptance_plan(policy=None) -> PairedRunPlan:
    doc = plan().model_dump(mode="python", exclude_unset=True)
    common = doc["case_plan"]["common_factors"]
    common["validator"] = FactorReference.resolved(
        "full-output-acceptance", acceptance_policy_hash(policy or bundle()),
    ).model_dump()
    common["output"] = "state_output"
    doc["trace_limits"] = limits()
    return PairedRunPlan.model_validate(doc)


async def test_restart_checks_the_saved_batch_without_starting_new_attempts(tmp_path: Path) -> None:
    plan_data, adapter, assessor = acceptance_plan(), Adapter(), Assessor()
    acceptance = binding(assessor)
    store = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=store, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert len(adapter.received) == 2
    assert len(head.verified.attempts) == 2
    assert [a.record.configuration for a in head.verified.attempts] == [B1, B2]
    assert head.verified.attempts[0].state_history is None
    assert all(a.record.execution_status == RUN_COMPLETED for a in head.verified.attempts)
    assert all(a.record.usage.agent_calls.value == 1 for a in head.verified.attempts)
    with pytest.raises(ExportIntegrityError, match="companion"):
        check_saved_paired_runs(head.directory, expected_plan=plan_data)
    before = len(assessor.calls)
    verified = await verify_acceptance_export(head.directory, acceptance=acceptance, expected_plan=plan_data)
    assert len(assessor.calls) == before + 2
    assert verified.attempts == head.verified.attempts
    restarted = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    resumed = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=restarted, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert resumed.sequence == head.sequence and len(adapter.received) == 2
    assessor.status = "unsupported"
    with pytest.raises(ExportIntegrityError, match="new check does not match the saved result"):
        await verify_acceptance_export(head.directory, acceptance=acceptance, expected_plan=plan_data)


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
async def test_checkpoint_reassessment_once_per_exact_attempt_per_operation(
    tmp_path: Path, durable: bool, invalid: bool,
) -> None:
    from test_single_agent_state_recovery import MemoryTestStore
    database = MemoryTestStore() if durable else None
    assessor, adapter = Assessor(), Adapter(invalid=invalid)
    acceptance, plan_data = binding(assessor), acceptance_plan()
    checkpoints = AcceptanceFileCheckpointStore(
        tmp_path / "authority", acceptance=acceptance, store=database,
    )
    head = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance, b2_store=database,
    )
    before = len(assessor.calls)
    assert await checkpoints.latest(plan_data) == head
    assert len(assessor.calls) == before + (0 if invalid else 2)
    if invalid:
        assert all(a.record.failure_class == "invalid_output" for a in head.verified.attempts)
    if database is not None:
        database.receipts.clear()
        with pytest.raises(ExportIntegrityError, match="state change record is missing"):
            await checkpoints.latest(plan_data)


@pytest.mark.parametrize("mutation", ["scope", "policy", "context", "claim check", "trace", "result"])
async def test_rehashed_acceptance_tamper_cannot_authorize_output(
    tmp_path: Path, mutation: str,
) -> None:
    import json

    from test_batch_archive_with_sources import rewrite

    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.experiments.storage.acceptance_archive import save_acceptance_archive
    plan_data, adapter, acceptance = acceptance_plan(), Adapter(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    copied = tmp_path / "copied"
    await save_acceptance_archive(
        copied, acceptance=acceptance, plan=plan_data, catalog=env(adapter).catalog,
        attempts=head.verified.attempts, export_id="copy", created_at="2026-01-01T00:00:00Z",
    )
    attempt_folder = f"runs/{head.verified.attempts[0].record.run_id}/"
    path = attempt_folder + ("trace.json" if mutation == "trace" else "acceptance.json")
    doc = json.loads((copied / path).read_bytes())
    if mutation == "scope":
        doc["run_id"] = "other-run"
    elif mutation == "policy":
        doc["bundle"]["assessor"]["settings"]["fixture"] = "changed"
    elif mutation == "context":
        doc["context"]["counts"]["agent_call_count"] += 1
    elif mutation == "claim check":
        doc["result"]["verification"]["claim_checks"][0]["reason"] = "forged reason"
    elif mutation == "result":
        doc["result"] = None
    else:
        for event in doc["events"]:
            if event["details"]["operation"]["kind"] == "verification":
                event["details"]["operation"]["verifier_version"] = "forged"
    rewrite(copied, path, doc)
    with pytest.raises((ExportIntegrityError, ArtifactRejectedError)):
        await verify_acceptance_export(copied, acceptance=acceptance, expected_plan=plan_data)


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_judge_result_stays_in_archive_without_another_call(
    tmp_path: Path, cancel: bool,
) -> None:
    import asyncio

    from incident_platform.output.full_acceptance import FullAcceptanceDependencyError
    class Broken(Assessor):
        async def assess(self, claims):
            self.calls.append(claims)
            if cancel:
                raise asyncio.CancelledError("original cancelled")
            raise RuntimeError("private dependency failure")
    assessor, adapter, plan_data = Broken(), Adapter(), acceptance_plan()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(asyncio.CancelledError if cancel else FullAcceptanceDependencyError):
        await run_paired_batch(
            plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert len(adapter.received) == len(assessor.calls) == 1
    head = await checkpoints.latest(plan_data)
    assert head is not None and len(head.verified.attempts) == 1
    assert len(assessor.calls) == 1
    assert head.verified.attempts[0].acceptance.result.outcome == (ACCEPTANCE_CANCELLED if cancel else ACCEPTANCE_FAILED)


@pytest.mark.parametrize("cancel", [False, True])
async def test_archive_check_reports_judge_timeout_and_passes_on_cancellation(
    tmp_path: Path, cancel: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from dataclasses import replace
    from types import SimpleNamespace

    import incident_platform.experiments.storage.check_saved_acceptance as revalidation
    policy = bundle().model_copy(update={"assessor_timeout_ms": 1000})
    acceptance, plan_data = binding(policy=policy), acceptance_plan(policy)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await run_paired_batch(
        plan_data, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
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

    # Only the fault phase controls expiry. Setup uses the same 1000 ms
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
    # Restore the original checker before checking the saved checkpoint again.
    assert await checkpoints.latest(plan_data) == head


async def test_reassessment_mutation_does_not_commit_changed_checkpoint(tmp_path: Path) -> None:
    from dataclasses import replace
    plan_data, acceptance = acceptance_plan(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await run_paired_batch(
        plan_data, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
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
        await changed.latest(plan_data)
    (target / "unregistered.txt").unlink()
    assert await checkpoints.latest(plan_data) == head


async def test_raw_b1_batch_archive_never_constructs_state(tmp_path: Path, monkeypatch) -> None:
    plan_data = acceptance_plan()
    plan_data = plan_data.model_copy(update={"inputs": plan_data.inputs[:1]})
    def forbidden(*args, **kwargs):
        raise AssertionError("B1 must not create or attach incident state.")
    monkeypatch.setattr("incident_platform.output.full_acceptance.bind_incident_state", forbidden)
    monkeypatch.setattr("incident_platform.experiments.runs.paired_runner.EvidenceStateSession", forbidden)
    acceptance = binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    head = await run_paired_batch(
        plan_data, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
        acceptance=acceptance,
    )
    assert len(head.verified.attempts) == 1
    assert head.verified.attempts[0].state_history is None
    assert not any("/state/" in path for path in head.verified.content)
    assert await checkpoints.latest(plan_data) == head


async def test_disagreement_keeps_original_observation_without_committing_or_retrying(tmp_path: Path) -> None:
    import json

    from incident_platform.experiments.runs.paired_execution import UncertainExecutionError
    class Changing(Assessor):
        async def assess(self, claims):
            if self.calls:
                self.status = "unsupported"
            return await super().assess(claims)
    assessor, adapter, plan_data = Changing(), Adapter(), acceptance_plan()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(ExportIntegrityError, match="new check does not match the saved result"):
        await run_paired_batch(
            plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    quarantined = tmp_path / "bundles" / "checkpoint-00000002.unaccepted"
    assert quarantined.is_dir()
    original = json.loads(next(quarantined.glob("runs/*/acceptance.json")).read_bytes())
    assert all(j["status"] == CLAIM_SUPPORTED for j in original["result"]["verification"]["claim_checks"])
    head = await checkpoints.latest(plan_data)
    assert head is not None and head.verified.manifest.in_flight is not None
    with pytest.raises(UncertainExecutionError):
        await run_paired_batch(
            plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert len(adapter.received) == 1


@pytest.mark.parametrize("collision", [False, True])
async def test_cancelled_publication_keeps_original_and_never_overwrites_quarantine(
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
    plan_data, adapter, assessor = acceptance_plan(), Adapter(), Pauses()
    acceptance = binding(assessor)
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    quarantined = tmp_path / "bundles" / "checkpoint-00000002.unaccepted"
    if collision:
        quarantined.mkdir(parents=True)
        (quarantined / "existing.txt").write_text("do not overwrite")
    task = asyncio.create_task(run_paired_batch(
        plan_data, env(adapter), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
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
        assert "Could not save the observation from the failed run" in str(error.value.__notes__)
    else:
        assert list(quarantined.glob("runs/*/acceptance.json"))
    head = await checkpoints.latest(plan_data)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert not head.verified.attempts and len(adapter.received) == 1


async def test_cancellation_after_archive_rename_does_not_commit_checkpoint(
    tmp_path: Path, monkeypatch,
) -> None:
    import asyncio

    from incident_platform.experiments.storage import publish_files

    original = publish_files._move_archive

    def interrupted(staging, directory, check_target, **options):
        original(staging, directory, check_target, **options)
        if directory.name == "checkpoint-00000002":
            raise asyncio.CancelledError("after rename")

    monkeypatch.setattr(publish_files, "_move_archive", interrupted)
    plan_data, acceptance = acceptance_plan(), binding()
    checkpoints = AcceptanceFileCheckpointStore(tmp_path / "authority", acceptance=acceptance)
    with pytest.raises(asyncio.CancelledError, match="after rename"):
        await run_paired_batch(
            plan_data, env(Adapter()), checkpoint_store=checkpoints, bundle_directory=tmp_path / "bundles",
            acceptance=acceptance,
        )
    assert list((tmp_path / "bundles" / "checkpoint-00000002").glob("runs/*/acceptance.json"))
    head = await checkpoints.latest(plan_data)
    assert head is not None and head.verified.manifest.in_flight is not None
    assert not head.verified.attempts
