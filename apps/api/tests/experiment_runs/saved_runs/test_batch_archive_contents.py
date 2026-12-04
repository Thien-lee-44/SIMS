"""An archive must keep the installed plan and its list of missing results."""

import json
from hashlib import sha256

import pytest
from test_batch_archive_validation import selected
from test_raw_evidence_workflow import ProcedureSampleReplies, installed

from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.tool_run_archive import (
    verify_common_export,
    write_common_export,
)


@pytest.mark.parametrize("change", ["unknown_file", "missing_file", "checksum", "results", "config_order",
    "config_values", "source_values", "missing_case_count", "usage", "installed_plan"])
async def test_empty_archive_requires_exact_installed_plan_bytes_and_inventory(change, tmp_path):
    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    directory = tmp_path / "empty"
    await write_common_export(directory, plan=plan, attempts=(), environment=env,
        export_id="empty", created_at=env.clock().isoformat())
    manifest_path = directory / "manifest.json"
    document = json.loads(manifest_path.read_bytes())
    path = f"configs/{config.config_id}.json"
    if change == "unknown_file":
        (directory / "unknown.json").write_text("{}")
    elif change == "missing_file":
        (directory / path).unlink()
    elif change == "checksum":
        (directory / path).write_text("{}")
    elif change == "results":
        document["result_refs"] = ["unexecuted-score.json"]
    elif change == "config_order":
        document["config_refs"] = ["configs/wrong.json"]
    elif change in ("config_values", "source_values"):
        path = path if change == "config_values" else f"sources/{config.config_id}.json"
        altered = json.loads((directory / path).read_bytes())
        if change == "config_values":
            altered["config_id"] = "different-config"
        else:
            altered["scenario_instance_id"] = "different-instance"
        raw = json.dumps(altered).encode()
        (directory / path).write_bytes(raw)
        for entry in document["artifact_index"]:
            if entry["path"] == path:
                entry["sha256"] = sha256(raw).hexdigest()
    elif change == "missing_case_count":
        document["missing_or_unexecuted"] = []
    elif change == "usage":
        document["total_attempt_usage"]["agent_calls"]["value"] = 1
    else:
        altered = plan.model_dump(mode="json")
        altered["configs"][0]["config_id"] = "another-installed-plan"
        plan = type(plan).model_validate(altered)
    manifest_path.write_text(json.dumps(document))
    with pytest.raises(ExportIntegrityError):
        await verify_common_export(directory, environment=env, expected_plan=plan)
    assert not adapter.received and assessor.calls == 0


@pytest.mark.parametrize("fault", ["recovery_scope", "run_scope", "run_path", "trace_ref", "raw_ref", "raw_bytes", "output_bytes"])
async def test_actual_assessed_attempt_keeps_exact_companion_and_output_inventory(fault, tmp_path):
    from incident_platform.experiments.runs.run_tool_cases import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )

    config, plan = selected()
    adapter = ProcedureSampleReplies()
    env, assessor = installed(adapter)
    assessor.status = "supported"  # Explicit test assessor, not measured model quality.
    original_generate = adapter.generate
    async def cited_reply(request):
        response = await original_generate(request)
        if response.completion_text is not None and len(adapter.received) == 2:
            payload = json.loads(response.completion_text)
            current = json.loads(request.messages[1].content)["reasoning_input"]["normalized_evidence"]
            payload["assessment"]["claims"][0]["evidence_ids"] = [current[0]["evidence_id"]]
            return response.model_copy(update={"completion_text": json.dumps(payload)})
        return response
    adapter.generate = cited_reply
    attempt = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    assert attempt.execution.acceptance.result.output is not None
    directory = tmp_path / "observed"
    saved = await write_common_export(directory, plan=plan, attempts=(attempt,), environment=env,
        export_id="actual-assessed-attempt", created_at=env.clock().isoformat())
    document = saved.manifest.model_dump(mode="json")
    prefix = f"runs/{attempt.record.run_id}"
    path = prefix + ("/recovery.json" if fault == "recovery_scope" else "/run-record.json")
    if fault in ("raw_bytes", "output_bytes"):
        path = prefix + ("/raw-output.txt" if fault == "raw_bytes" else "/output.json")
        raw = b"changed original bytes"
    else:
        value = json.loads((directory / path).read_bytes())
        if fault == "recovery_scope":
            value["incident_id"] = "different-incident"
        elif fault == "run_scope":
            value["config_id"] = "unplanned-config"
        elif fault == "trace_ref":
            value["artifact_refs"]["trace"] = prefix + "/unselected-trace.json"
        elif fault == "raw_ref":
            value["artifact_refs"]["raw_output"] = None
        raw = json.dumps(value).encode()
    (directory / path).write_bytes(raw)
    for entry in document["artifact_index"]:
        if entry["path"] == path:
            entry["sha256"] = sha256(raw).hexdigest()
    if fault == "run_path":
        other = prefix + "/other-record.json"
        (directory / path).rename(directory / other)
        document["runs"] = [other]
        for entry in document["artifact_index"]:
            if entry["path"] == path:
                entry["path"] = other
    (directory / "manifest.json").write_text(json.dumps(document))
    count = assessor.calls
    with pytest.raises(ExportIntegrityError):
        await verify_common_export(directory, environment=env, expected_plan=plan)
    assert len(adapter.received) == 2 and assessor.calls == count
