"""Tampered structural bundles remain non-authoritative even with accurate byte inventories."""

import json
from hashlib import sha256

import pytest
from test_benchmark_observation_boundaries import retained as _retained_fixture

from incident_platform.experiments.benchmark_archive import inspect_benchmark, write_benchmark
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.export import MANIFEST_PATH, ExportIntegrityError
from incident_platform.inference.model import Measurement
from incident_platform.tracing.errors import TraceValidationError

retained = _retained_fixture


@pytest.mark.parametrize("change", ["unindexed", "bytes", "case-collision", "listed-extra", "scoring",
    "config-inventory", "config-values", "run-path", "raw-bytes", "run-refs", "total-usage",
    "partial-state", "acceptance-trace"])
async def test_import_requires_complete_exact_original_inventory(retained, tmp_path, change):
    config, attempt, adapter = retained
    source = lambda _: attempt.planned_scenario
    directory = tmp_path / "import"
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    await write_benchmark(directory, plan=plan, attempts=(attempt,), source=source,
        export_id="original-structural-input", created_at="2026-01-01T00:00:00.000000Z")
    manifest = json.loads((directory / MANIFEST_PATH).read_bytes())

    def replace_bytes(path, data):
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(data)
        entry = next((item for item in manifest["artifact_index"] if item["path"] == path), None)
        if entry is None:
            manifest["artifact_index"].append({"path": path, "sha256": sha256(data).hexdigest()})
        else:
            entry["sha256"] = sha256(data).hexdigest()

    config_path = manifest["config_refs"][0]
    run_path = manifest["runs"][0]
    if change == "unindexed":
        (directory / "extra.txt").write_bytes(b"unindexed")
    elif change == "bytes":
        (directory / config_path).write_bytes(b"changed without byte binding")
    elif change == "case-collision":
        replace_bytes(config_path.upper(), (directory / config_path).read_bytes())
    elif change == "listed-extra":
        replace_bytes("extra.txt", b"accurately indexed but not an original companion")
    elif change == "scoring":
        manifest["result_refs"] = [config_path]
    elif change == "config-inventory":
        manifest["config_refs"] = [f"sources/{config.config_id}.json"]
    elif change == "config-values":
        document = json.loads((directory / config_path).read_bytes())
        document["config_id"] = "another-effective-configuration"
        replace_bytes(config_path, json.dumps(document).encode())
    elif change == "run-path":
        destination = "runs/wrong-run/run-record.json"
        replace_bytes(destination, (directory / run_path).read_bytes())
        (directory / run_path).unlink()
        manifest["artifact_index"] = [item for item in manifest["artifact_index"] if item["path"] != run_path]
        manifest["runs"] = [destination]
    elif change == "raw-bytes":
        replace_bytes(attempt.record.artifact_refs.raw_output, b"not the original planner bytes")
    elif change == "partial-state":
        replace_bytes(f"runs/{attempt.record.run_id}/state/target.json", b"{}")
    elif change == "run-refs":
        document = json.loads((directory / run_path).read_bytes())
        document["artifact_refs"]["raw_output"] = attempt.record.artifact_refs.trace
        replace_bytes(run_path, json.dumps(document).encode())
    elif change == "acceptance-trace":
        trace_path = attempt.record.artifact_refs.trace
        document = json.loads((directory / trace_path).read_bytes())
        event = next(
            event
            for event in document["events"]
            if event["phase"] == "started"
            and event["details"]["operation"]["kind"] == "verification"
        )
        event["details"]["operation"]["verifier_version"] = "different-version"
        replace_bytes(trace_path, json.dumps(document).encode())
    else:
        manifest["total_attempt_usage"]["llm_calls"] = Measurement.reported(999).model_dump(mode="json")
    (directory / MANIFEST_PATH).write_text(json.dumps(manifest), encoding="utf-8")
    if change == "acceptance-trace":
        # The original lifecycle parser must reject changing only one half
        # of a retained action pair before archive-specific joins even run.
        with pytest.raises(TraceValidationError, match="TRACE_CONTEXT_CHANGED"):
            await inspect_benchmark(directory, source=source, expected_plan=plan)
    else:
        with pytest.raises((ExportIntegrityError, ValueError)):
            await inspect_benchmark(directory, source=source, expected_plan=plan)
    assert len(adapter.received) == 3


async def test_genuine_supported_script_retains_exact_output_bytes_without_reassessment(tmp_path):
    from test_neutral_benchmark import NeutralEngineeringReplies, raw_environment, selected_config

    from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer

    class SupportedScript(NeutralEngineeringReplies):
        async def generate(self, request):
            response = await super().generate(request)
            if request.context.role == "verification":
                document = json.loads(response.completion_text)
                for judgment in document["judgments"]:
                    judgment["status"] = "supported"
                    judgment["reason"] = "Scripted support only."
                response = response.model_copy(update={"completion_text": json.dumps(document)})
            elif response.completion_text is not None:
                document = json.loads(response.completion_text)
                visible = json.loads(request.messages[1].content)["reasoning_input"]["normalized_evidence"]
                document["assessment"]["claims"][0]["evidence_ids"] = [visible[0]["evidence_id"]]
                response = response.model_copy(update={"completion_text": json.dumps(document)})
            return response

    config, _source = selected_config()
    adapter = SupportedScript()
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="supported-script-owner")
    completed = await producer.execute()
    attempt, = completed.verified.attempts
    assert attempt.execution.acceptance.result.output == attempt.execution.candidate, attempt.execution.calls[-1]
    assert attempt.execution.acceptance.result.restored().verification.all_supported
    directory = tmp_path / "structural-output"
    await write_benchmark(directory, plan=plan, attempts=(attempt,), source=lambda _: attempt.planned_scenario,
        export_id="supported-script-output", created_at="2026-01-01T00:00:00.000000Z")
    manifest = json.loads((directory / MANIFEST_PATH).read_bytes())
    output_path = attempt.record.artifact_refs.validated_output
    document = json.loads((directory / output_path).read_bytes())
    document["assessment"]["summary"] = "Not the actual supported candidate."
    changed = json.dumps(document).encode()
    (directory / output_path).write_bytes(changed)
    next(item for item in manifest["artifact_index"] if item["path"] == output_path)["sha256"] = sha256(changed).hexdigest()
    (directory / MANIFEST_PATH).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ExportIntegrityError, match="original observed output bytes"):
        await inspect_benchmark(directory, source=lambda _: attempt.planned_scenario, expected_plan=plan)
    assert len(adapter.received) == 3
