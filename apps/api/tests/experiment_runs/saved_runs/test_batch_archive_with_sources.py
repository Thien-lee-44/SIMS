"""Saved source archives and checkpoints reopened in another process."""

import asyncio
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_paired_batch_plans import make_plan_with_replay_start
from test_raw_evidence_runs import CATALOG, ORIGIN, PROMPT, SCENARIO_IDS, environment

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.experiments.inputs.paired_plan import (
    PairedRunPlan,
    RawAndStateManifest,
    ReservedAttempt,
    build_execution_configs,
)
from incident_platform.experiments.runs.evidence_attempt import AttemptEnvironment
from incident_platform.experiments.runs.evidence_batch import PlannedInstance
from incident_platform.experiments.runs.paired_execution import (
    UncertainExecutionError,
    _unknown_usage,
    run_paired_batch,
)
from incident_platform.experiments.runs.paired_runner import (
    PairedAttemptLog,
    PairedRunAttempt,
    run_paired_attempt,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import (
    PAIRED_RESULT_KIND,
    check_saved_paired_runs,
    save_paired_archive,
)
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointConflictError,
    FileCheckpointStore,
)
from incident_platform.experiments.storage.publish_files import FINAL_RESULT_NAME, load_final_result
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    RUN_FAILURE_CANCELLED,
    ExperimentRecordError,
    RetryPolicy,
    load_evidence_run_manifest_json,
)
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_CANCELLED, Measurement, Usage
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.scheduler import SUBMISSION_REJECTED
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.tracing.errors import TRACE_ACTION_LIFECYCLE_INVALID, TRACE_LIMIT_EXCEEDED
from incident_platform.tracing.model import StateOperation


def plan(
    *, all_cells: bool = False, repetitions: int = 1, retry: RetryPolicy | None = None
) -> PairedRunPlan:
    instances = tuple(
        PlannedInstance(scenario_id=sid, scenario_input_id=REPORTS_WITH_COPIES, evidence_variant=variant)
        for sid in (SCENARIO_IDS if all_cells else SCENARIO_IDS[:1])
        for variant in (EVIDENCE_VARIANTS if all_cells else (BASE_REPORTS,))
    )
    evidence_plan = make_plan_with_replay_start(instances=instances, repetitions=repetitions, seeds=(None,) * repetitions)
    if retry is not None:
        doc = evidence_plan.model_dump(mode="python", exclude_unset=True)
        doc["common_factors"]["inference"]["retry"] = retry.model_dump()
        evidence_plan = type(evidence_plan).model_validate(doc)
    return PairedRunPlan(
        case_plan=evidence_plan,
        inputs=(
            configuration(B1).configuration_specific,
            configuration(B2).configuration_specific,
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
    plan_data: PairedRunPlan, replies: list[FakeReply] | None = None
) -> tuple[PairedRunAttempt, ...]:
    configs = build_execution_configs(plan_data, CATALOG)
    adapter = FakeInferenceAdapter(replies or [FakeReply(completion_text="{}") for _ in configs])
    runtime, log = env(adapter), PairedAttemptLog()
    for config, _ in configs:
        await run_paired_attempt(
            config,
            dataclasses.replace(runtime, prompt=plan_data.prompt_for(config)),
            log,
            trace_limits=plan_data.trace_limits,
        )
    return log.attempts


def write_bundle(
    directory: Path,
    plan_data: PairedRunPlan,
    actual: tuple[PairedRunAttempt, ...] = (),
    **kwargs: object,
) -> RawAndStateManifest:
    return save_paired_archive(
        directory,
        plan=plan_data,
        catalog=CATALOG,
        attempts=actual,
        export_id="artifact-test",
        created_at=ORIGIN.isoformat(),
        checkpoint=True,
        **kwargs,
    )


def rewrite(directory: Path, relative: str, value: object) -> None:
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    (directory / relative).write_bytes(raw)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["schema_id"] == "paired_run_manifest"
    assert "schema_version" not in manifest
    for entry in manifest["artifact_index"]:
        if entry["path"] == relative:
            entry["sha256"] = hashlib.sha256(raw).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


async def test_comparison_archive_reopens_state_trace_sources_output_and_usage(
    tmp_path: Path,
) -> None:
    plan_data = plan(all_cells=True)
    measured = Usage(
        input_tokens=Measurement.reported(17),
        output_tokens=Measurement.reported(9),
        provider_latency_ms=Measurement.reported(3),
    )
    actual = await attempts(
        plan_data, [FakeReply(completion_text="{}", usage=measured) for _ in range(24)]
    )
    manifest = write_bundle(tmp_path / "bundle", plan_data, actual)
    verified = check_saved_paired_runs(tmp_path / "bundle", expected_plan=plan_data)
    assert len(verified.configs) == len(verified.attempts) == manifest.planned_run_count == 24
    assert verified.manifest.missing_or_unexecuted == ()
    assert verified.attempts == actual
    assert {a.record.configuration for a in actual} == {B1, B2}
    assert all(a.record.usage.input_tokens.value == 17 for a in verified.attempts)
    assert all(a.record.usage.provider_cost.amount is None for a in verified.attempts)
    with pytest.raises(ExperimentRecordError) as caught:
        load_evidence_run_manifest_json((tmp_path / "bundle" / "manifest.json").read_bytes())
    assert any(issue.loc == ("schema_id",) for issue in caught.value.violations)


def test_unattempted_every_cell_keeps_its_config_and_complete_source(tmp_path: Path) -> None:
    plan_data = plan(all_cells=True, repetitions=2)
    write_bundle(tmp_path / "bundle", plan_data)
    checked = check_saved_paired_runs(tmp_path / "bundle", expected_plan=plan_data)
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
    plan_data = plan()
    actual = await attempts(plan_data)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
    b2 = actual[-1]
    attempt_folder = f"runs/{b2.record.run_id}/"
    if kind == "extra":
        (directory / "unregistered.txt").write_text("not indexed")
    elif kind == "matrix":
        manifest = json.loads((directory / "manifest.json").read_text())
        manifest["config_refs"].pop()
        (directory / "manifest.json").write_text(json.dumps(manifest))
    else:
        relative = {
            "state": attempt_folder + "state/final.json",
            "delta": attempt_folder + "state/deltas/000001.json",
            "evidence": attempt_folder + "evidence/000001.json",
            "request": attempt_folder + "execution.json",
            "action": attempt_folder + "trace.json",
            "usage": attempt_folder + "run-record.json",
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
            document["reasoning_input"]["messages"][1]["content"] = '{"expected_answer":"injected"}'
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
        check_saved_paired_runs(directory, expected_plan=plan_data)


async def test_restarted_runner_skips_completed_runs(
    tmp_path: Path,
) -> None:
    plan_data = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    adapter = FakeInferenceAdapter(
        [FakeReply(completion_text="{}"), FakeReply(completion_text="{}")]
    )
    first = await run_paired_batch(
        plan_data,
        env(adapter),
        checkpoint_store=store,
        bundle_directory=tmp_path / "bundles",
    )
    assert len(first.verified.attempts) == len(adapter.received) == 2
    another = FakeInferenceAdapter([])
    resumed = await run_paired_batch(
        plan_data,
        env(another),
        checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
        bundle_directory=tmp_path / "other-bundles",
    )
    assert resumed.manifest_sha256 == first.manifest_sha256
    assert another.received == []
    assert len(list((tmp_path / "authority").glob("*.commit"))) == 5
    index = first.directory.parent / "result" / FINAL_RESULT_NAME
    (first.directory / FINAL_RESULT_NAME).write_bytes(index.read_bytes())
    with pytest.raises(ExportIntegrityError, match="inventory differs"):
        store.latest(plan_data)


async def test_graceful_cancellation_commits_actual_failure_and_unknown_cost(
    tmp_path: Path,
) -> None:
    plan_data = plan()
    adapter = FakeInferenceAdapter([FakeReply(hang=True)])
    store = FileCheckpointStore(tmp_path / "authority")
    task = asyncio.create_task(
        run_paired_batch(
            plan_data,
            env(adapter),
            checkpoint_store=store,
            bundle_directory=tmp_path / "bundles",
        )
    )
    await adapter.call_started(0).wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    head = FileCheckpointStore(tmp_path / "authority").latest(plan_data)
    assert head is not None and head.verified.manifest.in_flight is None
    (attempt,) = head.verified.attempts
    assert attempt.record.failure_class == RUN_FAILURE_CANCELLED
    assert attempt.record.usage.llm_calls.value == 1
    assert attempt.record.usage.provider_cost.amount is None
    assert attempt.artifacts.trace[0].status == CALL_CANCELLED


async def test_saved_attempt_needs_recovery_before_another_call(tmp_path: Path) -> None:
    plan_data = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    write_bundle(tmp_path / "root", plan_data)
    root = store.commit(tmp_path / "root", plan=plan_data, parent=None)
    reservation = ReservedAttempt(
        run_id="reserved-run",
        trace_id="reserved-trace",
        config_id=plan_data.expected_ids()[0],
        retry_of_run_id=None,
        usage=_unknown_usage(),
    )
    write_bundle(
        tmp_path / "unfinished-run",
        plan_data,
        checkpoint_sequence=1,
        parent_manifest_sha256=root.manifest_sha256,
        in_flight=reservation,
    )
    committed = store.commit(tmp_path / "unfinished-run", plan=plan_data, parent=root)
    assert committed.verified.manifest.in_flight.usage.llm_calls.value is None
    adapter = FakeInferenceAdapter([])
    with pytest.raises(UncertainExecutionError):
        await run_paired_batch(
            plan_data,
            env(adapter),
            checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
            bundle_directory=tmp_path / "later",
        )
    assert adapter.received == []


def test_store_does_not_accept_archive_claim_as_application_authority(tmp_path: Path) -> None:
    plan_data = plan()
    write_bundle(tmp_path / "bundle", plan_data)
    # An internally valid export exists; the independent namespace still has no receipt.
    store = FileCheckpointStore(tmp_path / "authority")
    assert store.latest(plan_data) is None
    with pytest.raises(CheckpointConflictError):
        FileCheckpointStore(tmp_path / "bundle").latest(plan_data)
    store.commit(tmp_path / "bundle", plan=plan_data, parent=None)
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    manifest["export_id"] = "self-consistent-rewrite"
    (tmp_path / "bundle" / "manifest.json").write_text(json.dumps(manifest))
    check_saved_paired_runs(tmp_path / "bundle", expected_plan=plan_data)
    with pytest.raises(CheckpointConflictError):
        store.latest(plan_data)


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


def run_process(script: str, tmp_path: Path, pytestconfig: pytest.Config) -> subprocess.CompletedProcess[str]:
    child_env = os.environ.copy()
    source = pytestconfig.rootpath / "src"
    test_paths = pytestconfig.getini("pythonpath")
    child_env["PYTHONPATH"] = os.pathsep.join(map(str, (source, *test_paths)))
    return subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env=child_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=40,
    )


def test_separate_interpreter_resume_skips_completed_cell(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    script = """
import asyncio,sys
from pathlib import Path
from test_batch_archive_with_sources import plan,env
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.runs.paired_execution import run_paired_batch
from incident_platform.inference import FakeInferenceAdapter,FakeReply
root=Path(sys.argv[1])
class StopAfterOne(FileCheckpointStore):
    def commit(self,*args,**kwargs):
        head=super().commit(*args,**kwargs)
        if len(head.verified.attempts)==1 and head.verified.manifest.in_flight is None:
            raise RuntimeError("The test coordinator stopped after saving.")
        return head
adapter=FakeInferenceAdapter([FakeReply(completion_text="{}")])
try:
    asyncio.run(run_paired_batch(plan(),env(adapter),checkpoint_store=StopAfterOne(root/"authority"),bundle_directory=root/"bundles"))
except RuntimeError as error:
    assert str(error)=="The test coordinator stopped after saving."
assert len(adapter.received)==1
"""
    run_process(script, tmp_path, pytestconfig)
    resumed = run_process(
        """
import asyncio,sys
from pathlib import Path
from test_batch_archive_with_sources import plan,env
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.runs.paired_execution import run_paired_batch
from incident_platform.inference import FakeInferenceAdapter,FakeReply
root=Path(sys.argv[1]); adapter=FakeInferenceAdapter([FakeReply(completion_text="{}")])
head=asyncio.run(run_paired_batch(plan(),env(adapter),checkpoint_store=FileCheckpointStore(root/"authority"),bundle_directory=root/"resumed"))
assert len(head.verified.attempts)==2
assert len(adapter.received)==1
assert {a.record.configuration for a in head.verified.attempts}=={"B1","B2"}
print("resumed-only-missing-cell")
""",
        tmp_path,
        pytestconfig,
    )
    assert "resumed-only-missing-cell" in resumed.stdout


def test_separate_interpreter_crash_reservation_blocks_dispatch(
    tmp_path: Path, pytestconfig: pytest.Config
) -> None:
    run_process(
        """
import os,sys
from pathlib import Path
from test_batch_archive_with_sources import plan,write_bundle
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage
root=Path(sys.argv[1]); plan_data=plan(); store=FileCheckpointStore(root/"authority")
write_bundle(root/"initial",plan_data); head=store.commit(root/"initial",plan=plan_data,parent=None)
reservation=ReservedAttempt(run_id="crashed-run",trace_id="crashed-trace",config_id=plan_data.expected_ids()[0],retry_of_run_id=None,usage=_unknown_usage())
write_bundle(root/"unfinished-run",plan_data,checkpoint_sequence=1,parent_manifest_sha256=head.manifest_sha256,in_flight=reservation)
store.commit(root/"unfinished-run",plan=plan_data,parent=head)
os._exit(0)
""",
        tmp_path,
        pytestconfig,
    )
    result = run_process(
        """
import asyncio,sys
from pathlib import Path
from test_batch_archive_with_sources import plan,env
from incident_platform.experiments.storage.paired_checkpoints import FileCheckpointStore
from incident_platform.experiments.runs.paired_execution import run_paired_batch,UncertainExecutionError
from incident_platform.inference import FakeInferenceAdapter
root=Path(sys.argv[1]); adapter=FakeInferenceAdapter([])
try:
    asyncio.run(run_paired_batch(plan(),env(adapter),checkpoint_store=FileCheckpointStore(root/"authority"),bundle_directory=root/"later"))
except UncertainExecutionError:
    pass
else:
    raise AssertionError("uncertain reservation was repeated")
assert adapter.received==[]
print("blocked-unknown-attempt")
""",
        tmp_path,
        pytestconfig,
    )
    assert "blocked-unknown-attempt" in result.stdout


def test_actual_cli_fake_demo_and_independent_resume(tmp_path: Path) -> None:
    scenarios = Path(__file__).resolve().parents[5] / "scenarios"
    command = [
        sys.executable,
        "-m",
        "incident_platform.experiments.commands.paired_runs",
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
    result_directory = Path(observed["manifest"]).parent
    checkpoint_directory = Path(observed["checkpoint_manifest"]).parent
    result_index = load_final_result(
        result_directory, expected_kind=PAIRED_RESULT_KIND, expected_entry="manifest.json",
    )
    assert result_index is not None
    assert load_final_result(checkpoint_directory) is None
    saved_files = {
        name: (result_directory / name).read_bytes()
        for name in (*result_index.files, FINAL_RESULT_NAME)
    }
    assert all((checkpoint_directory / name).read_bytes() == saved_files[name]
               for name in result_index.files)
    second = subprocess.run(
        command, env=os.environ.copy(), capture_output=True, text=True, check=True, timeout=40
    )
    resumed = json.loads(second.stdout)
    assert resumed["provider_dispatches_this_invocation"] == 0
    assert resumed["manifest"] == observed["manifest"]
    assert resumed["checkpoint_manifest"] == observed["checkpoint_manifest"]
    assert saved_files == {name: (result_directory / name).read_bytes() for name in saved_files}
    inspected = subprocess.run(
        [
            sys.executable,
            "-m",
            "incident_platform.experiments.commands.paired_runs",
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
    (result_directory / "manifest.json").write_bytes(saved_files["manifest.json"] + b"\n")
    with pytest.raises(ExportIntegrityError, match="final result file hash differs"):
        check_saved_paired_runs(result_directory)
    assert len(check_saved_paired_runs(checkpoint_directory).attempts) == 2


async def test_retry_policy_keeps_all_failed_and_successful_attempts(tmp_path: Path) -> None:
    from incident_platform.inference import ProviderError

    plan_data = plan(
        retry=RetryPolicy(
            policy_version="retry_provider_error",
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
    head = await run_paired_batch(
        plan_data,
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
        FileCheckpointStore(tmp_path / "authority").latest(plan_data).manifest_sha256
        == head.manifest_sha256
    )


def test_conflicting_commit_and_changed_plan_cannot_grant_dispatch_authority(
    tmp_path: Path,
) -> None:
    plan_data = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    write_bundle(tmp_path / "root", plan_data)
    root = store.commit(tmp_path / "root", plan=plan_data, parent=None)
    for label in ("first", "second"):
        write_bundle(
            tmp_path / label,
            plan_data,
            checkpoint_sequence=1,
            parent_manifest_sha256=root.manifest_sha256,
            in_flight=ReservedAttempt(
                run_id=label + "-run",
                trace_id=label + "-trace",
                config_id=plan_data.expected_ids()[0],
                retry_of_run_id=None,
                usage=_unknown_usage(),
            ),
        )
    store.commit(tmp_path / "first", plan=plan_data, parent=root)
    with pytest.raises(CheckpointConflictError):
        FileCheckpointStore(tmp_path / "authority").commit(
            tmp_path / "second", plan=plan_data, parent=root
        )
    with pytest.raises(CheckpointConflictError):
        store.latest(plan(repetitions=2))


def test_store_rejects_receipts_inside_an_export_bundle(tmp_path: Path) -> None:
    plan_data = plan()
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data)
    store = FileCheckpointStore(directory / "authority")
    with pytest.raises(CheckpointConflictError):
        store.commit(directory, plan=plan_data, parent=None)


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
async def test_bundle_reader_and_writer_reject_invalid_claims(
    tmp_path: Path, kind: str
) -> None:
    actual = await attempts(plan())
    plan_data = plan()
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
    b1, b2 = actual
    attempt_folder = f"runs/{b2.record.run_id}/"
    if kind == "no-manifest":
        (directory / "manifest.json").unlink()
    elif kind == "digest":
        (directory / attempt_folder / "raw-output.txt").write_text("changed")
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
        relative = attempt_folder + (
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
        relative = attempt_folder + "run-record.json"
        if kind == "root":
            relative = attempt_folder + "state/initial.json"
        elif kind in ("wrong-common", "wrong-repetition", "wrong-cell"):
            relative = f"configs/{b2.record.config_id}.json"
        elif kind in ("partial-delivery", "delivery-order", "unrecorded-input", "origin"):
            relative = attempt_folder + "execution.json"
        elif kind in ("action-basis", "action-result", "action-config"):
            relative = attempt_folder + "trace.json"
        elif kind == "raw-basis":
            relative = f"runs/{b1.record.run_id}/trace.json"
        document = json.loads((directory / relative).read_text())
        if kind == "root":
            document["hypotheses"][0]["statement"] = "Unapproved root declaration."
        elif kind == "binding":
            document["final_state"]["state_hash"]["value"] = "0" * 64
        elif kind == "raw-output":
            relative = attempt_folder + "raw-output.txt"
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
            document["configuration"] = B1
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
        check_saved_paired_runs(directory, expected_plan=plan_data)


async def test_failed_evidence_delivery_archives_only_records_already_accepted(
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
            return SubmissionResult(SUBMISSION_REJECTED, {"code": "TEST_REJECTED_DELIVERY"})
        return await original(self, submission)

    monkeypatch.setattr(EvidenceIngestionService, "submit", reject_first)
    plan_data = plan()
    only_b2 = plan_data.model_copy(
        update={
            "inputs": (plan_data.inputs[1],),
        }
    )
    actual = await attempts(only_b2)
    write_bundle(tmp_path / "bundle", only_b2, actual)
    checked = check_saved_paired_runs(tmp_path / "bundle", expected_plan=only_b2)
    assert checked.attempts[0].record.failure_class == "scenario_failed"
    assert checked.attempts[0].artifacts.reasoning_input is None
    assert len(checked.attempts[0].state_history.stored_evidence_records) > 0


async def test_application_authority_rejects_erasing_committed_history(tmp_path: Path) -> None:
    plan_data = plan()
    store = FileCheckpointStore(tmp_path / "authority")
    head = await run_paired_batch(
        plan_data,
        env(FakeInferenceAdapter([FakeReply(completion_text="{}") for _ in range(2)])),
        checkpoint_store=store,
        bundle_directory=tmp_path / "bundles",
    )
    write_bundle(
        tmp_path / "erased",
        plan_data,
        checkpoint_sequence=head.sequence + 1,
        parent_manifest_sha256=head.manifest_sha256,
    )
    check_saved_paired_runs(tmp_path / "erased", expected_plan=plan_data)
    with pytest.raises(CheckpointConflictError):
        store.commit(tmp_path / "erased", plan=plan_data, parent=head)


def test_plan_and_manifest_shape_gates_are_exact() -> None:
    from incident_platform.experiments.inputs.paired_plan import load_paired_manifest

    plan_data = plan()
    with pytest.raises(ValidationError):
        PairedRunPlan.model_validate(
            {
                **plan_data.model_dump(mode="python", exclude_unset=True),
                "inputs": (plan_data.inputs[0], plan_data.inputs[0]),
            }
        )
    with pytest.raises(ValidationError):
        PairedRunPlan.model_validate(
            {
                **plan_data.model_dump(mode="python", exclude_unset=True),
                "prompts": (
                    PROMPT.model_copy(
                        update={"prompt": PROMPT.prompt.model_copy(update={"prompt_id": "foreign"})}
                    ),
                ),
            }
        )
    with pytest.raises(ExportIntegrityError):
        load_paired_manifest("[]")


async def test_rehashed_state_builder_role_is_rejected(tmp_path: Path) -> None:
    plan_data = plan()
    actual = await attempts(plan_data)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
    relative = f"runs/{actual[-1].record.run_id}/state/deltas/000001.json"
    delta = json.loads((directory / relative).read_text())
    delta["actor"]["role"] = "evidence-checking"
    rewrite(directory, relative, delta)
    with pytest.raises(ExportIntegrityError, match="state built from the approved reports"):
        check_saved_paired_runs(directory, expected_plan=plan_data)


@pytest.mark.parametrize("stage", ["admission", "finish", "operation", "cancelled", "rejected"])
async def test_failed_state_write_keeps_history_when_the_archive_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str,
) -> None:
    from incident_platform.contracts.errors import ContractViolation
    from incident_platform.state.evidence_session import EvidenceStateSession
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
            raise TraceValidationError(TRACE_LIMIT_EXCEEDED)
        return original_begin(self, **kwargs)

    def finish(*args: object, **kwargs: object) -> None:
        raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)

    def reject(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(TraceSession, "begin", begin)
    if stage == "finish":
        monkeypatch.setattr(TraceSession, "finish", finish)
    if stage in ("operation", "cancelled", "rejected"):
        monkeypatch.setattr(EvidenceStateSession, "accept_delta", reject)
    plan_data = plan()
    config, _ = build_execution_configs(plan_data, CATALOG)[1]
    log = PairedAttemptLog()
    adapter = FakeInferenceAdapter([])
    if stage == "cancelled":
        with pytest.raises(asyncio.CancelledError) as caught:
            await run_paired_attempt(config, env(adapter), log, trace_limits=plan_data.trace_limits)
        assert caught.value is failure
    else:
        await run_paired_attempt(config, env(adapter), log, trace_limits=plan_data.trace_limits)
    (actual,) = log.attempts
    assert adapter.received == [] and actual.artifacts.raw_output is None
    assert actual.record.failure_class == (RUN_FAILURE_CANCELLED if stage == "cancelled" else "scenario_failed")
    history = actual.state_history
    assert history is not None
    assert len(history.stored_evidence_records) == 1
    assert len(history.accepted_deltas) == (1 if stage == "finish" else 0)
    assert len(actual.action_trace.events) == (
        0 if stage == "admission" else 1 if stage == "finish" else 2
    )
    assert actual.action_trace.trace_status == ("open" if stage == "finish" else "sealed")
    assert "private" not in actual.action_trace.model_dump_json()
    write_bundle(tmp_path / "bundle", plan_data, (actual,))
    assert check_saved_paired_runs(tmp_path / "bundle").attempts == (actual,)


@pytest.mark.parametrize("kind", ["delta", "before", "after", "actor", "partial", "order"])
async def test_rehashed_state_actions_require_exact_saved_replay(
    tmp_path: Path, kind: str,
) -> None:
    plan_data = plan()
    actual = await attempts(plan_data)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
    relative = f"runs/{actual[-1].record.run_id}/trace.json"
    document = json.loads((directory / relative).read_text())
    events = document["events"]
    if kind == "delta":
        for event in events[:2]:
            event["details"]["operation"]["delta"]["delta_id"] = "unsaved_state_change"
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
        check_saved_paired_runs(directory, expected_plan=plan_data)


async def test_completed_b2_run_requires_the_state_actions_in_its_trace(tmp_path: Path) -> None:
    plan_data = plan()
    actual = await attempts(plan_data)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
    relative = f"runs/{actual[-1].record.run_id}/trace.json"
    document = json.loads((directory / relative).read_text())
    document["events"] = document["events"][-2:]
    for index, event in enumerate(document["events"]):
        event["sequence"] = index
    rewrite(directory, relative, document)
    with pytest.raises(ExportIntegrityError):
        check_saved_paired_runs(directory, expected_plan=plan_data)


@pytest.mark.parametrize("configuration_flag", [B1, B2])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_pre_result_port_failure_cannot_gain_an_available_action_outcome(
    tmp_path: Path, configuration_flag: str, cancelled: bool
) -> None:
    from test_raw_evidence_runs import LIMITS

    from incident_platform.inference.model import InferenceRequest, InferenceResult
    from incident_platform.inference.port import CallRecorder, InferencePort
    from incident_platform.tracing.inference import _observation
    from incident_platform.tracing.model import RawAndStateTrace

    class BrokenPort(InferencePort):
        async def invoke(self, request: InferenceRequest) -> InferenceResult:
            if cancelled:
                raise asyncio.CancelledError()
            raise RuntimeError("test pre-result port failure")

    adapter = FakeInferenceAdapter([])

    def broken_port(recorder: CallRecorder) -> InferencePort:
        return BrokenPort(adapter, limits=LIMITS, recorder=recorder)

    plan_data = plan()
    config = next(
        c
        for c, _ in build_execution_configs(plan_data, CATALOG)
        if c.configuration == configuration_flag
    )
    log = PairedAttemptLog()
    with pytest.raises(asyncio.CancelledError if cancelled else RuntimeError):
        await run_paired_attempt(
            config,
            dataclasses.replace(env(adapter), port_factory=broken_port),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (actual,) = log.attempts
    assert actual.artifacts.trace == () and adapter.received == []
    assert actual.record.failure_class == (RUN_FAILURE_CANCELLED if cancelled else "runner_error")
    directory = tmp_path / "honest"
    write_bundle(directory, plan_data, (actual,))
    assert check_saved_paired_runs(directory).attempts == (actual,)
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
        status=observed.status, result=observed.result.model_dump(mode="json"), issues=[]
    )
    forged = dataclasses.replace(actual, action_trace=RawAndStateTrace.model_validate(forged_trace))
    with pytest.raises(ExportIntegrityError, match="no saved inference result"):
        write_bundle(tmp_path / "forged", plan_data, (forged,))
    rewrite(directory, f"runs/{actual.record.run_id}/trace.json", forged_trace)
    with pytest.raises(ExportIntegrityError, match="no saved inference result"):
        check_saved_paired_runs(directory)


async def test_export_keeps_a_model_call_that_has_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.session import TraceSession

    def fail_finish(*args: object, **kwargs: object) -> None:
        raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)

    monkeypatch.setattr(TraceSession, "finish", fail_finish)
    plan_data = plan()
    config, _ = build_execution_configs(plan_data, CATALOG)[0]
    log = PairedAttemptLog()
    with pytest.raises(TraceValidationError):
        await run_paired_attempt(
            config,
            env(FakeInferenceAdapter([FakeReply(completion_text="{}")])),
            log,
            trace_limits=TRACE_LIMITS,
        )
    (actual,) = log.attempts
    assert actual.action_trace.trace_status == "open"
    assert len(actual.artifacts.trace) == 1
    write_bundle(tmp_path / "bundle", plan_data, (actual,))
    assert check_saved_paired_runs(tmp_path / "bundle").attempts == (actual,)


@pytest.mark.parametrize("target_cell", [(B2, 1), (B1, 2)])
@pytest.mark.parametrize("changed_field", ["difficulty", "event"])
def test_one_controlled_identity_requires_the_same_complete_source(
    tmp_path: Path, target_cell: tuple[str, int], changed_field: str
) -> None:
    from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
    from incident_platform.experiments.inputs.paired_hashes import (
        check_raw_and_state_hashes,
        hash_input_comparison_settings,
        hash_raw_and_state_config,
    )
    from incident_platform.scenario.loader import parse_scenario

    plan_data = plan(repetitions=2)
    config, source = next(
        (c, s)
        for c, s in build_execution_configs(plan_data, CATALOG)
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
            "comparison_inputs_hash": hash_input_comparison_settings(modified_config, modified_source),
        }
    )
    modified_config = modified_config.model_copy(
        update={
            "config_hash": hash_raw_and_state_config(modified_config),
        }
    )
    check_raw_and_state_hashes(modified_config, modified_source, replay_origin=ORIGIN)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data)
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
        check_saved_paired_runs(directory, expected_plan=plan_data)


@pytest.mark.parametrize("field", ["planned_event_count", "sequence"])
@pytest.mark.parametrize("value", [True, 1.0])
async def test_delivery_observation_counts_require_exact_integers(
    field: str, value: object
) -> None:
    from incident_platform.experiments.storage.paired_archive import _source_records
    from incident_platform.experiments.storage.run_records import TraceRecord

    plan_data = plan()
    (actual, _) = await attempts(plan_data)
    config, source = build_execution_configs(plan_data, CATALOG)[0]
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
        schema_id=ACTION_TRACE_KIND,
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
    from incident_platform.experiments.inputs.paired_plan import load_paired_manifest
    from incident_platform.scenario.catalog import ScenarioInputSelectionError

    plan_data = plan()
    mixed = make_plan_with_replay_start(
        instances=tuple(
            PlannedInstance(
                scenario_id=SCENARIO_IDS[0], scenario_input_id=revision, evidence_variant=BASE_REPORTS
            )
            for revision in ("sensor_and_staff_reports", REPORTS_WITH_COPIES)
        )
    )
    document = plan_data.model_dump(mode="python", exclude_unset=True)
    document["case_plan"] = mixed
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_SELECTED_TWICE"):
        PairedRunPlan.model_validate(document)
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["plan"]["case_plan"] = mixed.model_dump(mode="json", exclude_unset=True)
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_SELECTED_TWICE"):
        load_paired_manifest(json.dumps(manifest))


def inspect_cli(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "incident_platform.experiments.commands.paired_runs", "inspect", str(directory)],
        env=os.environ.copy(), capture_output=True, text=True, timeout=40, check=False,
    )


@pytest.mark.parametrize("executed", [0, 1, 2])
async def test_inspect_is_read_only_and_keeps_attempt_facts(
    tmp_path: Path, executed: int,
) -> None:
    plan_data = plan()
    actual = (await attempts(plan_data))[:executed]
    directory = tmp_path / "bundle"
    write_bundle(directory, plan_data, actual)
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


async def test_inspection_separates_failed_originals_retries_and_unfinished_runs(tmp_path: Path) -> None:
    from incident_platform.inference import ProviderError

    plan_data = plan(retry=RetryPolicy(
        policy_version="retry_provider_error", max_attempts=2, retry_on=("provider_error",),
    ))
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="fake-down")),
        FakeReply(completion_text="{}"), FakeReply(completion_text="{}"),
    ])
    head = await run_paired_batch(
        plan_data, env(adapter), checkpoint_store=FileCheckpointStore(tmp_path / "authority"),
        bundle_directory=tmp_path / "bundles",
    )
    observed = json.loads(inspect_cli(head.directory).stdout)
    assert len(observed["attempts"]) == 3
    failed = next(row for row in observed["attempts"] if row["failure_class"] == "provider_error")
    retry = next(row for row in observed["attempts"] if row["retry_of_run_id"] == failed["run_id"])
    assert failed["config_id"] == retry["config_id"]
    assert len(adapter.received) == 3
    reservation = ReservedAttempt(
        run_id="reserved-run", trace_id="reserved-trace", config_id=plan_data.expected_ids()[0],
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    write_bundle(tmp_path / "unfinished-run", plan_data, in_flight=reservation)
    observed = json.loads(inspect_cli(tmp_path / "unfinished-run").stdout)
    assert observed["attempts"] == []
    assert observed["in_flight"] == reservation.model_dump(mode="json")
    assert observed["in_flight"]["usage"]["llm_calls"]["value"] is None
    assert len(observed["missing_or_unexecuted"]) == 2
