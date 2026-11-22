"""Raw v3 bundles and real process-restart checkpoints; fake inference only."""

import asyncio
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_b1_pilot_runner import CATALOG, ORIGIN, PROMPT, SCENARIO_IDS, environment
from test_paired_batch_planning import make_v2_plan
from test_source_bound_batch_runner import TRACE_LIMITS, configuration

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.batch import PlannedInstance
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_archive import verify_v3_export, write_v3_export
from incident_platform.experiments.paired_checkpoint import (
    CheckpointConflictError,
    FileCheckpointStore,
)
from incident_platform.experiments.paired_execution import (
    UncertainExecutionError,
    _unknown_usage,
    execute_frozen_batch,
)
from incident_platform.experiments.paired_plan import (
    ExportManifestV2,
    FrozenExecutionPlan,
    ReservedAttempt,
    derive_execution_configs,
)
from incident_platform.experiments.paired_runner import (
    AttemptResultV3,
    InMemoryAttemptLogV3,
    run_attempt_v3,
)
from incident_platform.experiments.records import RetryPolicy, load_export_manifest_json
from incident_platform.experiments.runner import AttemptEnvironment
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import Measurement, Usage
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.tracing.model import StateOperation


def plan(
    *, all_cells: bool = False, repetitions: int = 1, retry: RetryPolicy | None = None
) -> FrozenExecutionPlan:
    instances = tuple(
        PlannedInstance(scenario_id=sid, scenario_version="r2", evidence_variant=variant)
        for sid in (SCENARIO_IDS if all_cells else SCENARIO_IDS[:1])
        for variant in (EVIDENCE_VARIANTS if all_cells else ("clean",))
    )
    pilot = make_v2_plan(instances=instances, repetitions=repetitions, seeds=(None,) * repetitions)
    if retry is not None:
        doc = pilot.model_dump(mode="python", exclude_unset=True)
        doc["common_factors"]["inference"]["retry"] = retry.model_dump()
        pilot = type(pilot).model_validate(doc)
    return FrozenExecutionPlan(
        pilot_plan=pilot,
        inputs=(
            configuration("B1").configuration_specific,
            configuration("B2").configuration_specific,
        ),
        prompts=(PROMPT,),
        trace_limits=TRACE_LIMITS,
    )


def env(adapter: FakeInferenceAdapter) -> AttemptEnvironment:
    return dataclasses.replace(
        environment(adapter),
        new_id=lambda: "id-" + uuid.uuid4().hex,
        clock=lambda: datetime.now(UTC),
    )


async def attempts(
    frozen: FrozenExecutionPlan, replies: list[FakeReply] | None = None
) -> tuple[AttemptResultV3, ...]:
    configs = derive_execution_configs(frozen, CATALOG)
    adapter = FakeInferenceAdapter(replies or [FakeReply(completion_text="{}") for _ in configs])
    runtime, log = env(adapter), InMemoryAttemptLogV3()
    for config, _ in configs:
        await run_attempt_v3(
            config,
            dataclasses.replace(runtime, prompt=frozen.prompt_for(config)),
            log,
            trace_limits=frozen.trace_limits,
        )
    return log.attempts


def write_bundle(
    directory: Path,
    frozen: FrozenExecutionPlan,
    actual: tuple[AttemptResultV3, ...] = (),
    **kwargs: object,
) -> ExportManifestV2:
    return write_v3_export(
        directory,
        plan=frozen,
        catalog=CATALOG,
        attempts=actual,
        export_id="artifact-test",
        created_at=ORIGIN.isoformat(),
        **kwargs,
    )


def rewrite(directory: Path, relative: str, value: object) -> None:
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    (directory / relative).write_bytes(raw)
    manifest = json.loads((directory / "manifest.json").read_text())
    for entry in manifest["artifact_index"]:
        if entry["path"] == relative:
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


async def test_full_current_dev_matrix_roundtrips_state_trace_sources_output_and_usage(
    tmp_path: Path,
) -> None:
    frozen = plan(all_cells=True)
    measured = Usage(
        input_tokens=Measurement.reported(17),
        output_tokens=Measurement.reported(9),
        provider_latency_ms=Measurement.reported(3),
    )
    actual = await attempts(
        frozen, [FakeReply(completion_text="{}", usage=measured) for _ in range(24)]
    )
    manifest = write_bundle(tmp_path / "bundle", frozen, actual)
    verified = verify_v3_export(tmp_path / "bundle", expected_plan=frozen)
    assert len(verified.configs) == len(verified.attempts) == manifest.planned_run_count == 24
    assert verified.manifest.missing_or_unexecuted == ()
    assert verified.attempts == actual
    assert {a.record.configuration for a in actual} == {"B1", "B2"}
    assert all(a.record.usage.input_tokens.value == 17 for a in verified.attempts)
    assert all(a.record.usage.provider_cost.amount is None for a in verified.attempts)
    with pytest.raises(EnvelopeError):
        load_export_manifest_json((tmp_path / "bundle" / "manifest.json").read_bytes())


def test_unattempted_every_cell_retains_its_config_and_complete_source(tmp_path: Path) -> None:
    frozen = plan(all_cells=True, repetitions=2)
    write_bundle(tmp_path / "bundle", frozen)
    checked = verify_v3_export(tmp_path / "bundle", expected_plan=frozen)
    assert len(checked.configs) == len(checked.manifest.missing_or_unexecuted) == 48
    assert checked.attempts == ()
    for config in checked.configs:
        assert f"sources/{config.config_id}.json" in checked.content


@pytest.mark.parametrize(
    "kind",
    [
        "state",
        "delta",
        "evidence",
        "request",
        "action",
        "usage",
        "source",
        "extra",
        "matrix",
        "config-path",
    ],
)
async def test_independent_verifier_rejects_rehashed_semantic_tampering(
    tmp_path: Path, kind: str
) -> None:
    frozen = plan()
    actual = await attempts(frozen)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    b2 = actual[-1]
    own = f"runs/{b2.record.run_id}/"
    if kind == "extra":
        (directory / "unregistered.txt").write_text("not indexed")
    elif kind == "matrix":
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["config_refs"].pop()
        (directory / "manifest.json").write_text(json.dumps(manifest))
    else:
        relative = {
            "state": own + "state/final.json",
            "delta": own + "state/deltas/000001.json",
            "evidence": own + "evidence/000001.json",
            "request": own + "execution.json",
            "action": own + "trace.json",
            "usage": own + "run-record.json",
            "source": f"sources/{b2.record.config_id}.json",
            "config-path": f"configs/{actual[0].record.config_id}.json",
        }[kind]
        document = json.loads((directory / relative).read_text())
        if kind == "state":
            document["hypotheses"][0]["statement"] = "Forged state fact."
        elif kind == "delta":
            document["changes"][0]["evidence_ref"]["evidence_id"] = "future-evidence"
        elif kind == "evidence":
            document["payload"] = {"forged": True}
        elif kind == "request":
            document["reasoning_input"]["messages"][1]["content"] = '{"gold":"injected"}'
        elif kind == "action":
            document["events"][0]["actor"]["agent_id"] = "other-agent"
        elif kind == "usage":
            document["usage"]["input_tokens"] = {
                "value": 999,
                "availability": "reported",
                "reason": None,
            }
        elif kind == "source":
            document["events"][0]["evidence_input"]["payload"] = {"forged": True}
        else:
            document = json.loads(
                (directory / f"configs/{actual[-1].record.config_id}.json").read_text()
            )
        rewrite(directory, relative, document)
    with pytest.raises((ArtifactRejectedError, ExportIntegrityError, ValidationError)):
        verify_v3_export(directory, expected_plan=frozen)


async def test_durable_store_and_fresh_coordinator_skip_committed_completed_cells(
    tmp_path: Path,
) -> None:
    frozen = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text="{}"), FakeReply(completion_text="{}")]
    )
    first = await execute_frozen_batch(
        frozen,
        env(adapter),
        checkpoint_store=store,
        bundle_directory=tmp_path / "bundles",
    )
    assert len(first.verified.attempts) == len(adapter.received) == 2
    another = FakeInferenceAdapter([])
    resumed = await execute_frozen_batch(
        frozen,
        env(another),
        checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
        bundle_directory=tmp_path / "other-bundles",
    )
    assert resumed.manifest_sha256 == first.manifest_sha256
    assert another.received == []
    assert len(list((tmp_path / "authority").glob("*.commit"))) == 5


async def test_graceful_cancellation_commits_actual_failure_and_unknown_cost(
    tmp_path: Path,
) -> None:
    frozen = plan()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    store = FileCheckpointStore(tmp_path / "authority")
    task = asyncio.create_task(
        execute_frozen_batch(
            frozen,
            env(adapter),
            checkpoint_store=store,
            bundle_directory=tmp_path / "bundles",
        )
    )
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    head = FileCheckpointStore(tmp_path / "authority").latest(frozen)
    assert head is not None and head.verified.manifest.in_flight is None
    (attempt,) = head.verified.attempts
    assert attempt.record.failure_class == "cancelled"
    assert attempt.record.usage.llm_calls.value == 1
    assert attempt.record.usage.provider_cost.amount is None
    assert attempt.artifacts.trace[0].status == "cancelled"


async def test_inflight_requires_reconciliation_and_cannot_authorize_repeat(tmp_path: Path) -> None:
    frozen = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    write_bundle(tmp_path / "root", frozen)
    root = store.commit(tmp_path / "root", plan=frozen, parent=None)
    pending = ReservedAttempt(
        run_id="pending-run",
        trace_id="pending-trace",
        config_id=frozen.expected_ids()[0],
        retry_of_run_id=None,
        usage=_unknown_usage(),
    )
    write_bundle(
        tmp_path / "pending",
        frozen,
        checkpoint_sequence=1,
        parent_manifest_sha256=root.manifest_sha256,
        in_flight=pending,
    )
    committed = store.commit(tmp_path / "pending", plan=frozen, parent=root)
    assert committed.verified.manifest.in_flight.usage.llm_calls.value is None
    adapter = FakeInferenceAdapter([])
    with pytest.raises(UncertainExecutionError):
        await execute_frozen_batch(
            frozen,
            env(adapter),
            checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
            bundle_directory=tmp_path / "later",
        )
    assert adapter.received == []


def test_store_does_not_accept_archive_claim_as_application_authority(tmp_path: Path) -> None:
    frozen = plan()
    write_bundle(tmp_path / "bundle", frozen)
    # An internally valid export exists; the independent namespace still has no receipt.
    store = FileCheckpointStore(tmp_path / "authority")
    assert store.latest(frozen) is None
    with pytest.raises(CheckpointConflictError):
        FileCheckpointStore(tmp_path / "bundle").latest(frozen)
    store.commit(tmp_path / "bundle", plan=frozen, parent=None)
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    manifest["export_id"] = "self-consistent-rewrite"
    (tmp_path / "bundle" / "manifest.json").write_text(json.dumps(manifest))
    verify_v3_export(tmp_path / "bundle", expected_plan=frozen)
    with pytest.raises(CheckpointConflictError):
        store.latest(frozen)


@pytest.mark.parametrize("kind", ["partial", "lock", "gap"])
def test_uncertain_receipt_storage_fails_closed(tmp_path: Path, kind: str) -> None:
    authority = tmp_path / "authority"
    store = FileCheckpointStore(authority)
    (
        authority
        / {"partial": ".00000000.partial", "lock": ".coordinator.lock", "gap": "00000001.commit"}[
            kind
        ]
    ).write_text("{}")
    with pytest.raises(CheckpointConflictError):
        store.latest(plan())


def run_process(script: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    child_env = os.environ.copy()
    test_directory = str(Path(__file__).resolve().parent)
    inherited_pythonpath = child_env.get("PYTHONPATH")
    child_env["PYTHONPATH"] = os.pathsep.join(
        (test_directory, inherited_pythonpath) if inherited_pythonpath else (test_directory,)
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=child_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )


def test_separate_interpreter_resume_skips_completed_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    script = """
import asyncio,sys
from pathlib import Path
from test_source_bound_batch_archive import plan,env
from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.inference import FakeInferenceAdapter,FakeReply
root=Path(sys.argv[1])
class StopAfterOne(FileCheckpointStore):
    def commit(self,*args,**kwargs):
        head=super().commit(*args,**kwargs)
        if len(head.verified.attempts)==1 and head.verified.manifest.in_flight is None:
            raise RuntimeError("test coordinator stopped at committed boundary")
        return head
adapter=FakeInferenceAdapter([FakeReply(completion_text="{}")])
try:
    asyncio.run(execute_frozen_batch(plan(),env(adapter),checkpoint_store=StopAfterOne(root/"authority"),bundle_directory=root/"bundles"))
except RuntimeError as error:
    assert str(error)=="test coordinator stopped at committed boundary"
assert len(adapter.received)==1
"""
    run_process(script, tmp_path)
    resumed = run_process(
        """
import asyncio,sys
from pathlib import Path
from test_source_bound_batch_archive import plan,env
from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
from incident_platform.experiments.paired_execution import execute_frozen_batch
from incident_platform.inference import FakeInferenceAdapter,FakeReply
root=Path(sys.argv[1]); adapter=FakeInferenceAdapter([FakeReply(completion_text="{}")])
head=asyncio.run(execute_frozen_batch(plan(),env(adapter),checkpoint_store=FileCheckpointStore(root/"authority"),bundle_directory=root/"resumed"))
assert len(head.verified.attempts)==2
assert len(adapter.received)==1
assert {a.record.configuration for a in head.verified.attempts}=={"B1","B2"}
print("resumed-only-missing-cell")
""",
        tmp_path,
    )
    assert "resumed-only-missing-cell" in resumed.stdout


def test_separate_interpreter_crash_reservation_blocks_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    run_process(
        """
import os,sys
from pathlib import Path
from test_source_bound_batch_archive import plan,write_bundle
from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.paired_execution import _unknown_usage
root=Path(sys.argv[1]); frozen=plan(); store=FileCheckpointStore(root/"authority")
write_bundle(root/"initial",frozen); head=store.commit(root/"initial",plan=frozen,parent=None)
pending=ReservedAttempt(run_id="crashed-run",trace_id="crashed-trace",config_id=frozen.expected_ids()[0],retry_of_run_id=None,usage=_unknown_usage())
write_bundle(root/"pending",frozen,checkpoint_sequence=1,parent_manifest_sha256=head.manifest_sha256,in_flight=pending)
store.commit(root/"pending",plan=frozen,parent=head)
os._exit(0)
""",
        tmp_path,
    )
    result = run_process(
        """
import asyncio,sys
from pathlib import Path
from test_source_bound_batch_archive import plan,env
from incident_platform.experiments.paired_checkpoint import FileCheckpointStore
from incident_platform.experiments.paired_execution import execute_frozen_batch,UncertainExecutionError
from incident_platform.inference import FakeInferenceAdapter
root=Path(sys.argv[1]); adapter=FakeInferenceAdapter([])
try:
    asyncio.run(execute_frozen_batch(plan(),env(adapter),checkpoint_store=FileCheckpointStore(root/"authority"),bundle_directory=root/"later"))
except UncertainExecutionError:
    pass
else:
    raise AssertionError("uncertain reservation was repeated")
assert adapter.received==[]
print("blocked-unknown-attempt")
""",
        tmp_path,
    )
    assert "blocked-unknown-attempt" in result.stdout


def test_actual_cli_fake_demo_and_independent_resume(tmp_path: Path) -> None:
    scenarios = Path(__file__).resolve().parents[3] / "scenarios"
    command = [
        sys.executable,
        "-m",
        "incident_platform.experiments.paired_cli",
        "demo-fake",
        "--scenarios",
        str(scenarios),
        "--bundles",
        str(tmp_path / "bundles"),
        "--checkpoint-store",
        str(tmp_path / "authority"),
    ]
    first = subprocess.run(
        command, env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=40
    )
    observed = json.loads(first.stdout)
    assert observed["committed_attempts"] == observed["provider_dispatches_this_invocation"] == 2
    second = subprocess.run(
        command, env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=40
    )
    resumed = json.loads(second.stdout)
    assert resumed["provider_dispatches_this_invocation"] == 0
    inspected = subprocess.run(
        [
            sys.executable,
            "-m",
            "incident_platform.experiments.paired_cli",
            "verify",
            str(Path(resumed["manifest"]).parent),
        ],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )
    result = json.loads(inspected.stdout)
    assert result["quality_metrics"] == "not_computed" and result["resume_authority"] is False


async def test_retry_policy_preserves_all_failed_and_successful_attempts(tmp_path: Path) -> None:
    from incident_platform.inference import ProviderError

    frozen = plan(
        retry=RetryPolicy(
            policy_version="checkpoint-retry-r1",
            max_attempts=2,
            retry_on=("provider_error",),
        )
    )
    adapter = FakeInferenceAdapter(
        [
            FakeReply(error=ProviderError(provider_code="fake-down")),
            FakeReply(completion_text="{}"),
            FakeReply(completion_text="{}"),
        ]
    )
    head = await execute_frozen_batch(
        frozen,
        env(adapter),
        checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
        bundle_directory=tmp_path / "bundles",
    )
    actual = head.verified.attempts
    assert len(actual) == len(adapter.received) == 3
    assert actual[0].record.failure_class == "provider_error"
    assert actual[1].record.retry_of_run_id == actual[0].record.run_id
    assert actual[1].record.config_id == actual[0].record.config_id
    assert all(a.record.usage.llm_calls.value == 1 for a in actual)
    assert (
        FileCheckpointStore(tmp_path / "authority").latest(frozen).manifest_sha256
        == head.manifest_sha256
    )


def test_conflicting_commit_and_changed_plan_cannot_grant_dispatch_authority(
    tmp_path: Path,
) -> None:
    frozen = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    write_bundle(tmp_path / "root", frozen)
    root = store.commit(tmp_path / "root", plan=frozen, parent=None)
    for label in ("first", "second"):
        write_bundle(
            tmp_path / label,
            frozen,
            checkpoint_sequence=1,
            parent_manifest_sha256=root.manifest_sha256,
            in_flight=ReservedAttempt(
                run_id=label + "-run",
                trace_id=label + "-trace",
                config_id=frozen.expected_ids()[0],
                retry_of_run_id=None,
                usage=_unknown_usage(),
            ),
        )
    store.commit(tmp_path / "first", plan=frozen, parent=root)
    with pytest.raises(CheckpointConflictError):
        FileCheckpointStore(tmp_path / "authority").commit(
            tmp_path / "second", plan=frozen, parent=root
        )
    with pytest.raises(CheckpointConflictError):
        store.latest(plan(repetitions=2))


def test_store_rejects_receipts_inside_an_export_bundle(tmp_path: Path) -> None:
    frozen = plan()
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen)
    store = FileCheckpointStore(directory / "authority")
    with pytest.raises(CheckpointConflictError):
        store.commit(directory, plan=frozen, parent=None)


@pytest.mark.parametrize(
    "kind",
    [
        "no-manifest",
        "digest",
        "indexed-extra",
        "missing-source",
        "delta-gap",
        "evidence-gap",
        "root",
        "binding",
        "raw-output",
        "wrong-run",
        "wrong-output-path",
        "wrong-configuration",
        "wrong-common",
        "wrong-repetition",
        "wrong-cell",
        "partial-delivery",
        "delivery-order",
        "unrecorded-input",
        "origin",
        "action-basis",
        "action-result",
        "action-config",
        "raw-basis",
        "unsupported-result",
    ],
)
async def test_bundle_boundaries_reject_incomplete_or_forged_claims(
    tmp_path: Path, kind: str
) -> None:
    actual = await attempts(plan())
    frozen = plan()
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    b1, b2 = actual
    own = f"runs/{b2.record.run_id}/"
    if kind == "no-manifest":
        (directory / "manifest.json").unlink()
    elif kind == "digest":
        (directory / own / "raw-output.txt").write_text("changed")
    elif kind == "indexed-extra":
        manifest = json.loads((directory / "manifest.json").read_text())
        raw = b"{}"
        (directory / "unknown.json").write_bytes(raw)
        manifest["artifact_index"].append(
            {"path": "unknown.json", "sha256": hashlib.sha256(raw).hexdigest()}
        )
        (directory / "manifest.json").write_text(json.dumps(manifest))
    elif kind == "missing-source":
        relative = f"sources/{b2.record.config_id}.json"
        (directory / relative).unlink()
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["artifact_index"] = [
            entry for entry in manifest["artifact_index"] if entry["path"] != relative
        ]
        (directory / "manifest.json").write_text(json.dumps(manifest))
    elif kind in ("delta-gap", "evidence-gap"):
        relative = own + (
            "state/deltas/000001.json" if kind == "delta-gap" else "evidence/000001.json"
        )
        replacement = relative.replace("000001", "000099")
        (directory / relative).rename(directory / replacement)
        manifest = json.loads((directory / "manifest.json").read_text())
        for entry in manifest["artifact_index"]:
            if entry["path"] == relative:
                entry["path"] = replacement
        (directory / "manifest.json").write_text(json.dumps(manifest))
    elif kind == "unsupported-result":
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["result_refs"] = ["unsupported-quality.json"]
        (directory / "manifest.json").write_text(json.dumps(manifest))
    else:
        relative = own + "run-record.json"
        if kind == "root":
            relative = own + "state/initial.json"
        elif kind in ("wrong-common", "wrong-repetition", "wrong-cell"):
            relative = f"configs/{b2.record.config_id}.json"
        elif kind in ("partial-delivery", "delivery-order", "unrecorded-input", "origin"):
            relative = own + "execution.json"
        elif kind in ("action-basis", "action-result", "action-config"):
            relative = own + "trace.json"
        elif kind == "raw-basis":
            relative = f"runs/{b1.record.run_id}/trace.json"
        document = json.loads((directory / relative).read_text())
        if kind == "root":
            document["hypotheses"][0]["statement"] = "Unapproved root declaration."
        elif kind == "binding":
            document["final_state"]["state_hash"]["value"] = "0" * 64
        elif kind == "raw-output":
            relative = own + "raw-output.txt"
            raw = b"rehashed different completion"
            (directory / relative).write_bytes(raw)
            manifest = json.loads((directory / "manifest.json").read_text())
            for entry in manifest["artifact_index"]:
                if entry["path"] == relative:
                    entry["sha256"] = hashlib.sha256(raw).hexdigest()
            (directory / "manifest.json").write_text(json.dumps(manifest))
        elif kind == "wrong-run":
            document["incident_id"] = "foreign-incident"
        elif kind == "wrong-output-path":
            document["artifact_refs"]["raw_output"] = "runs/foreign/raw-output.txt"
        elif kind == "wrong-configuration":
            document["configuration"] = "B1"
            document["final_state"] = None
        elif kind == "wrong-common":
            document["common_factors"]["inference"]["timeout_ms"] = 4000
        elif kind == "wrong-repetition":
            document["repetition_index"] = 2
        elif kind == "wrong-cell":
            document["scenario"]["evidence_variant"] = "missing"
        elif kind == "partial-delivery":
            document["scenario_run"]["scenario_run"]["outcomes"].pop()
        elif kind == "delivery-order":
            document["scenario_run"]["scenario_run"]["outcomes"][0]["event_id"] = "foreign-event"
        elif kind == "unrecorded-input":
            document["scenario_run"] = {"recorded": False}
        elif kind == "origin":
            document["scenario_run"]["scenario_run"]["run_origin"] = "2025-01-01T00:00:00.000000Z"
        elif kind == "action-basis":
            for event in document["events"]:
                event["basis"]["state"]["state_hash"]["value"] = "0" * 64
        elif kind == "action-result":
            document["events"][-1]["details"]["result"]["inference"]["usage"]["input_tokens"] = {
                "value": 999,
                "availability": "reported",
                "reason": None,
            }
        elif kind == "action-config":
            document["config"]["config_id"] = "foreign-config"
            for event in document["events"]:
                event["config_id"] = "foreign-config"
        elif kind == "raw-basis":
            for event in document["events"]:
                event["basis"]["input"]["reference"]["input_id"] = "foreign-input"
        if kind != "raw-output":
            rewrite(directory, relative, document)
    with pytest.raises((ArtifactRejectedError, ExportIntegrityError, ValidationError)):
        verify_v3_export(directory, expected_plan=frozen)


async def test_rejected_delivery_failure_keeps_only_actual_canonical_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.ingestion.service import EvidenceIngestionService
    from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult

    original = EvidenceIngestionService.submit
    calls = 0

    async def reject_first(
        self: EvidenceIngestionService, submission: EvidenceSubmission
    ) -> SubmissionResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SubmissionResult("rejected", {"code": "TEST_REJECTED_DELIVERY"})
        return await original(self, submission)

    monkeypatch.setattr(EvidenceIngestionService, "submit", reject_first)
    frozen = plan()
    only_b2 = frozen.model_copy(
        update={
            "inputs": (frozen.inputs[1],),
        }
    )
    actual = await attempts(only_b2)
    write_bundle(tmp_path / "bundle", only_b2, actual)
    checked = verify_v3_export(tmp_path / "bundle", expected_plan=only_b2)
    assert checked.attempts[0].record.failure_class == "scenario_failed"
    assert checked.attempts[0].artifacts.reasoning_input is None
    assert len(checked.attempts[0].state_history.canonical_evidence_records) > 0


async def test_application_authority_rejects_erasing_committed_history(tmp_path: Path) -> None:
    frozen = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    head = await execute_frozen_batch(
        frozen,
        env(FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])),
        checkpoint_store=store,
        bundle_directory=tmp_path / "bundles",
    )
    write_bundle(
        tmp_path / "erased",
        frozen,
        checkpoint_sequence=head.sequence + 1,
        parent_manifest_sha256=head.manifest_sha256,
    )
    verify_v3_export(tmp_path / "erased", expected_plan=frozen)
    with pytest.raises(CheckpointConflictError):
        store.commit(tmp_path / "erased", plan=frozen, parent=head)


def test_plan_and_manifest_shape_gates_are_exact() -> None:
    from incident_platform.experiments.paired_plan import load_manifest_v2

    frozen = plan()
    with pytest.raises(ValidationError):
        FrozenExecutionPlan.model_validate(
            {
                **frozen.model_dump(mode="python", exclude_unset=True),
                "inputs": (frozen.inputs[0], frozen.inputs[0]),
            }
        )
    with pytest.raises(ValidationError):
        FrozenExecutionPlan.model_validate(
            {
                **frozen.model_dump(mode="python", exclude_unset=True),
                "prompts": (
                    PROMPT.model_copy(
                        update={"prompt": PROMPT.prompt.model_copy(update={"prompt_id": "foreign"})}
                    ),
                ),
            }
        )
    with pytest.raises(ExportIntegrityError):
        load_manifest_v2("[]")


async def test_rehashed_state_builder_role_is_rejected(tmp_path: Path) -> None:
    frozen = plan()
    actual = await attempts(frozen)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    relative = f"runs/{actual[-1].record.run_id}/state/deltas/000001.json"
    delta = json.loads((directory / relative).read_text())
    delta["actor"]["role"] = "evidence-checking"
    rewrite(directory, relative, delta)
    with pytest.raises(ExportIntegrityError, match="approved evidence projection"):
        verify_v3_export(directory, expected_plan=frozen)


@pytest.mark.parametrize("stage", ["admission", "finish", "operation", "cancelled", "rejected"])
async def test_state_capture_failure_retains_history_and_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    from incident_platform.contracts.errors import ContractViolation
    from incident_platform.experiments.b2 import B2StateSession
    from incident_platform.state.transition import StateTransitionError
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.session import TraceSession

    failure = (
        asyncio.CancelledError("private cancellation text") if stage == "cancelled"
        else StateTransitionError((ContractViolation("TEST_REJECTED", (), "private input"),))
        if stage == "rejected" else RuntimeError("private operation text")
    )
    original_begin = TraceSession.begin

    def begin(self: TraceSession, **kwargs: object) -> object:
        if stage == "admission" and isinstance(kwargs["operation"], StateOperation):
            raise TraceValidationError("TRACE_LIMIT_EXCEEDED")
        return original_begin(self, **kwargs)

    def finish(*args: object, **kwargs: object) -> None:
        raise TraceValidationError("TRACE_ACTION_LIFECYCLE_INVALID")

    def reject(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(TraceSession, "begin", begin)
    if stage == "finish":
        monkeypatch.setattr(TraceSession, "finish", finish)
    if stage in ("operation", "cancelled", "rejected"):
        monkeypatch.setattr(B2StateSession, "accept_delta", reject)
    frozen = plan()
    config, _ = derive_execution_configs(frozen, CATALOG)[1]
    log = InMemoryAttemptLogV3()
    adapter = FakeInferenceAdapter([])
    if stage == "cancelled":
        with pytest.raises(asyncio.CancelledError) as caught:
            await run_attempt_v3(config, env(adapter), log, trace_limits=frozen.trace_limits)
        assert caught.value is failure
    else:
        await run_attempt_v3(config, env(adapter), log, trace_limits=frozen.trace_limits)
    (actual,) = log.attempts
    assert adapter.received == [] and actual.artifacts.raw_output is None
    assert actual.record.failure_class == ("cancelled" if stage == "cancelled" else "scenario_failed")
    history = actual.state_history
    assert history is not None
    assert len(history.canonical_evidence_records) == 1
    assert len(history.accepted_deltas) == (1 if stage == "finish" else 0)
    assert len(actual.action_trace.events) == (
        0 if stage == "admission" else 1 if stage == "finish" else 2
    )
    assert actual.action_trace.capture_status == ("open" if stage == "finish" else "sealed")
    assert "private" not in actual.action_trace.model_dump_json()
    write_bundle(tmp_path / "bundle", frozen, (actual,))
    assert verify_v3_export(tmp_path / "bundle").attempts == (actual,)


@pytest.mark.parametrize("kind", ["delta", "before", "after", "actor", "partial", "order"])
async def test_rehashed_state_actions_require_exact_retained_replay(
    tmp_path: Path, kind: str,
) -> None:
    frozen = plan()
    actual = await attempts(frozen)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    relative = f"runs/{actual[-1].record.run_id}/trace.json"
    document = json.loads((directory / relative).read_text())
    events = document["events"]
    if kind == "delta":
        for event in events[:2]:
            event["details"]["operation"]["delta"]["delta_id"] = "not-retained"
    elif kind == "before":
        for event in events[:2]:
            event["basis"]["state"]["state_hash"]["value"] = "0" * 64
    elif kind == "after":
        events[1]["details"]["result"]["after"]["state_hash"]["value"] = "0" * 64
    elif kind == "actor":
        for event in events[:2]:
            event["actor"]["component_id"] = "other-builder"
    elif kind == "partial":
        document["events"] = events[2:]
    else:
        document["events"] = events[-2:] + events[:-2]
    for index, event in enumerate(document["events"]):
        event["sequence"] = index
    rewrite(directory, relative, document)
    with pytest.raises(ExportIntegrityError):
        verify_v3_export(directory, expected_plan=frozen)


async def test_exact_legacy_llm_only_action_shape_remains_readable(tmp_path: Path) -> None:
    frozen = plan()
    actual = await attempts(frozen)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    relative = f"runs/{actual[-1].record.run_id}/trace.json"
    document = json.loads((directory / relative).read_text())
    document["events"] = document["events"][-2:]
    for index, event in enumerate(document["events"]):
        event["sequence"] = index
    rewrite(directory, relative, document)
    before = (directory / relative).read_bytes()
    verified = verify_v3_export(directory, expected_plan=frozen)
    assert len(verified.attempts[-1].action_trace.events) == 2
    assert verified.content[relative] == before


def test_pinned_pre_state_capture_bundle_keeps_exact_historical_bytes(tmp_path: Path) -> None:
    # Actual untouched e834532 producer, not a new trace with its State actions erased.
    fixture = Path(__file__).parent / "fixtures/experiments/legacy-b1-b2-v3.zip"
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == (
        "8b7a38288a76f759337cf91d35d0fbb6c9715df95671c303d0c5bfe0d95f5776"
    )
    with zipfile.ZipFile(fixture) as archive:
        archive.extractall(tmp_path)
        original = {name: archive.read(name) for name in archive.namelist()}
    verified = verify_v3_export(tmp_path)
    assert {attempt.record.configuration for attempt in verified.attempts} == {"B1", "B2"}
    assert all(len(attempt.action_trace.events) == 2 for attempt in verified.attempts)
    assert all(data == (tmp_path / name).read_bytes() for name, data in original.items())
    assert all(verified.content[name] == data for name, data in original.items()
               if name != "manifest.json")


@pytest.mark.parametrize("configuration_flag", ["B1", "B2"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_pre_result_port_failure_cannot_gain_an_available_action_outcome(
    tmp_path: Path, configuration_flag: str, cancelled: bool
) -> None:
    from test_b1_pilot_runner import LIMITS

    from incident_platform.inference.model import InferenceRequest, InferenceResult
    from incident_platform.inference.port import CallRecorder, InferencePort
    from incident_platform.tracing.inference import _observation
    from incident_platform.tracing.model import TraceRecordV3

    class BrokenPort(InferencePort):
        async def invoke(self, request: InferenceRequest) -> InferenceResult:
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError("test pre-result port failure")

    adapter = FakeInferenceAdapter([])

    def broken_port(recorder: CallRecorder) -> InferencePort:
        return BrokenPort(adapter, limits=LIMITS, recorder=recorder)

    frozen = plan()
    config = next(
        c
        for c, _ in derive_execution_configs(frozen, CATALOG)
        if c.configuration == configuration_flag
    )
    log = InMemoryAttemptLogV3()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await run_attempt_v3(
            config,
            dataclasses.replace(env(adapter), port_factory=broken_port),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (actual,) = log.attempts
    assert actual.artifacts.trace == () and adapter.received == []
    assert actual.record.failure_class == ("cancelled" if cancelled else "runner_error")
    directory = tmp_path / "honest"
    write_bundle(directory, frozen, (actual,))
    assert verify_v3_export(directory).attempts == (actual,)
    request = actual.artifacts.reasoning_input
    assert request is not None
    synthetic_result = await InferencePort(
        FakeInferenceAdapter([FakeReply(completion_text="{}")]), limits=LIMITS
    ).invoke(request)
    observed = _observation(
        synthetic_result, request, actual.action_trace.events[-2].details.operation.request
    )
    forged_trace = actual.action_trace.model_dump(mode="json")
    forged_trace["events"][-1]["details"].update(
        status=observed.status, result=observed.result.model_dump(mode="json"), diagnostics=[]
    )
    forged = dataclasses.replace(actual, action_trace=TraceRecordV3.model_validate(forged_trace))
    with pytest.raises(ExportIntegrityError, match="no retained inference result"):
        write_bundle(tmp_path / "forged", frozen, (forged,))
    rewrite(directory, f"runs/{actual.record.run_id}/trace.json", forged_trace)
    with pytest.raises(ExportIntegrityError, match="no retained inference result"):
        verify_v3_export(directory)


async def test_open_action_capture_preserves_actual_call_during_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.session import TraceSession

    def fail_finish(*args: object, **kwargs: object) -> None:
        raise TraceValidationError("TRACE_ACTION_LIFECYCLE_INVALID")

    monkeypatch.setattr(TraceSession, "finish", fail_finish)
    frozen = plan()
    config, _ = derive_execution_configs(frozen, CATALOG)[0]
    log = InMemoryAttemptLogV3()
    with pytest.raises(TraceValidationError):
        await run_attempt_v3(
            config,
            env(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (actual,) = log.attempts
    assert actual.action_trace.capture_status == "open"
    assert len(actual.artifacts.trace) == 1
    write_bundle(tmp_path / "bundle", frozen, (actual,))
    assert verify_v3_export(tmp_path / "bundle").attempts == (actual,)


@pytest.mark.parametrize("target_cell", [("B2", 1), ("B1", 2)])
@pytest.mark.parametrize("changed_field", ["difficulty", "event"])
def test_one_controlled_identity_requires_the_same_complete_source(
    tmp_path: Path, target_cell: tuple[str, int], changed_field: str
) -> None:
    from incident_platform.experiments.identities import hash_event_sequence
    from incident_platform.experiments.paired_identities import (
        _config_hash,
        shared_factors_v3,
        verify_identities_v3,
    )
    from incident_platform.scenario.loader import parse_scenario

    frozen = plan(repetitions=2)
    config, source = next(
        (c, s)
        for c, s in derive_execution_configs(frozen, CATALOG)
        if (c.configuration, c.repetition_index) == target_cell
    )
    source_doc = source.model_dump(mode="json", exclude_unset=True)
    if changed_field == "difficulty":
        source_doc["difficulty"] = "complex" if source.difficulty != "complex" else "simple"
    else:
        source_doc["events"][0]["evidence_input"]["payload"]["review_fixture"] = True
    modified_source = parse_scenario(source_doc)
    modified_config = config.model_copy(
        update={
            "scenario": config.scenario.model_copy(
                update={
                    "event_sequence_identity": hash_event_sequence(modified_source),
                }
            ),
        }
    )
    modified_config = modified_config.model_copy(
        update={
            "shared_factors_fingerprint": shared_factors_v3(modified_config, modified_source),
        }
    )
    modified_config = modified_config.model_copy(
        update={
            "config_hash": _config_hash(modified_config),
        }
    )
    verify_identities_v3(modified_config, modified_source, replay_origin=ORIGIN)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen)
    rewrite(directory, f"sources/{config.config_id}.json", source_doc)
    rewrite(
        directory,
        f"configs/{config.config_id}.json",
        modified_config.model_dump(
            mode="json",
            exclude_unset=True,
        ),
    )
    with pytest.raises(ExportIntegrityError, match="differing full sources"):
        verify_v3_export(directory, expected_plan=frozen)


@pytest.mark.parametrize("field", ["planned_event_count", "sequence"])
@pytest.mark.parametrize("value", [True, 1.0])
async def test_delivery_observation_counts_require_exact_integers(
    field: str, value: object
) -> None:
    from incident_platform.experiments.paired_archive import _source_records
    from incident_platform.experiments.records import TraceRecord

    frozen = plan()
    (actual, _) = await attempts(frozen)
    config, source = derive_execution_configs(frozen, CATALOG)[0]
    source = source.model_copy(update={"events": source.events[:1]})
    scenario_run = json.loads(json.dumps(actual.artifacts.scenario_run))
    raw = scenario_run["scenario_run"]
    raw["planned_event_count"] = 1
    raw["outcomes"] = raw["outcomes"][:1]
    if field == "sequence":
        raw["outcomes"][0][field] = value
    else:
        raw[field] = value
    execution = TraceRecord(
        schema_id="trace_record",
        schema_version="1.0.0",
        run_id=actual.record.run_id,
        trace_id=actual.record.trace_id,
        incident_id=actual.record.incident_id,
        scenario_run=scenario_run,
        reasoning_input=None,
        calls=(),
    )
    with pytest.raises(ExportIntegrityError):
        _source_records(actual.record, execution, config, source)


def test_mixed_base_revisions_are_rejected_before_manifest_matrix_verification(
    tmp_path: Path,
) -> None:
    from incident_platform.experiments.paired_plan import load_manifest_v2
    from incident_platform.scenario.catalog import ReleaseSelectionError

    frozen = plan()
    mixed = make_v2_plan(
        instances=tuple(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_version=revision, evidence_variant="clean"
            )
            for revision in ("r1", "r2")
        )
    )
    document = frozen.model_dump(mode="python", exclude_unset=True)
    document["pilot_plan"] = mixed
    with pytest.raises(ReleaseSelectionError, match="MULTIPLE_BASE_REVISIONS"):
        FrozenExecutionPlan.model_validate(document)
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["plan"]["pilot_plan"] = mixed.model_dump(mode="json", exclude_unset=True)
    with pytest.raises(ReleaseSelectionError, match="MULTIPLE_BASE_REVISIONS"):
        load_manifest_v2(json.dumps(manifest))


def inspect_cli(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "incident_platform.experiments.paired_cli", "inspect", str(directory)],
        env=os.environ.copy(), capture_output=True, text=True, timeout=40, check=False,
    )


@pytest.mark.parametrize("executed", [0, 1, 2])
async def test_inspect_is_read_only_and_preserves_attempt_facts(
    tmp_path: Path, executed: int,
) -> None:
    frozen = plan()
    actual = (await attempts(frozen))[:executed]
    directory = tmp_path / "bundle"
    write_bundle(directory, frozen, actual)
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    first = inspect_cli(directory)
    assert first.returncode == 0, first.stderr
    assert inspect_cli(directory).stdout == first.stdout
    observed = json.loads(first.stdout)
    assert observed["inspection_only"] is True
    assert observed["resume_authority"] is False
    assert observed["quality_metrics"] == "not_computed"
    assert "not semantic approval" in observed["notice"]
    assert len(observed["cells"]) == observed["planned_run_count"] == 2
    assert len(observed["attempts"]) == executed
    assert len(observed["missing_or_unexecuted"]) == 2 - executed
    assert observed["in_flight"] is None
    for row in observed["attempts"]:
        record = next(item.record for item in actual if item.record.run_id == row["run_id"])
        assert row == record.model_dump(mode="json", include=set(row))
        assert row["usage"]["provider_cost"]["amount"] is None
        assert row["usage"]["tool_calls"]["value"] == 0
    assert before == {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }
    (directory / "manifest.json").write_text("{}")
    blocked = inspect_cli(directory)
    assert blocked.returncode == 2
    assert json.loads(blocked.stdout)["execution"] == "blocked"
    assert "attempts" not in json.loads(blocked.stdout)


async def test_inspect_keeps_failed_retry_and_pending_separate(tmp_path: Path) -> None:
    from incident_platform.inference import ProviderError

    frozen = plan(retry=RetryPolicy(
        policy_version="checkpoint-retry-r1", max_attempts=2, retry_on=("provider_error",),
    ))
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="fake-down")),
        FakeReply(completion_text="{}"), FakeReply(completion_text="{}"),
    ])
    head = await execute_frozen_batch(
        frozen, env(adapter), checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
        bundle_directory=tmp_path / "bundles",
    )
    observed = json.loads(inspect_cli(head.directory).stdout)
    assert len(observed["attempts"]) == 3
    failed = next(row for row in observed["attempts"] if row["failure_class"] == "provider_error")
    retry = next(row for row in observed["attempts"] if row["retry_of_run_id"] == failed["run_id"])
    assert failed["config_id"] == retry["config_id"]
    assert len(adapter.received) == 3
    pending = ReservedAttempt(
        run_id="pending-run", trace_id="pending-trace", config_id=frozen.expected_ids()[0],
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    write_bundle(tmp_path / "pending", frozen, in_flight=pending)
    observed = json.loads(inspect_cli(tmp_path / "pending").stdout)
    assert observed["attempts"] == []
    assert observed["in_flight"] == pending.model_dump(mode="json")
    assert observed["in_flight"]["usage"]["llm_calls"]["value"] is None
    assert len(observed["missing_or_unexecuted"]) == 2
