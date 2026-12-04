"""The run must keep all planned cases and use matching settings."""

import pytest
from pydantic import ValidationError
from test_raw_evidence_workflow import ProcedureSampleReplies, installed
from tool_call_test_setup import configured

from incident_platform.contracts.baselines import B1, B2
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.tool_run_plan import (
    CommonExportManifest,
    SourceToolRunPlan,
    parse_common_manifest,
)
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.output_run_records import SourceToolRunSettings
from incident_platform.experiments.storage.tool_run_archive import write_common_export


@pytest.mark.parametrize("change", ["duplicate_id", "batch", "duplicate_cell", "resources", "source", "prompt"])
def test_matrix_rejects_incompatible_or_duplicate_cells(change):
    first, _ = configured(B1)
    second, _ = configured(B2)
    value = second.model_dump(mode="json")
    if change == "duplicate_id":
        value["config_id"] = first.config_id
    elif change == "batch":
        value["batch_id"] = "different-batch"
    elif change == "duplicate_cell":
        value = first.model_dump(mode="json")
        value["config_id"] = "second-same-cell"
    elif change == "resources":
        value["common_factors"]["resources"]["max_calls"] += 1
    elif change == "source":
        value["scenario"]["scenario_instance_id"] = "different-source-instance"
    else:
        value["configuration_specific"]["instructions"] += " Different reasoning."
    with pytest.raises(ValidationError):
        SourceToolRunPlan(policy_version="source-tool-run-plan", configs=(first, SourceToolRunSettings.model_validate(value)))


@pytest.mark.parametrize("change", ["batch", "planned_cases", "duplicate_refs", "parent", "missing_cell", "reservation"])
async def test_manifest_keeps_every_planned_cell_and_exact_chain(change, tmp_path):
    config, _ = configured()
    env, _ = installed(ProcedureSampleReplies())
    plan = SourceToolRunPlan(policy_version="source-tool-run-plan", configs=(config,))
    actual = await write_common_export(tmp_path / "empty", plan=plan, attempts=(), environment=env,
        export_id="empty-original", created_at=env.clock().isoformat())
    value = actual.manifest.model_dump(mode="json")
    assert value["schema_id"] == "tool_run_manifest"
    assert "schema_version" not in value
    if change == "batch":
        value["batch_id"] = "different-batch"
    elif change == "planned_cases":
        value["planned_run_count"] += 1
    elif change == "duplicate_refs":
        value["runs"] = ["runs/duplicate.json", "runs/duplicate.json"]
    elif change == "parent":
        value["checkpoint_sequence"] = 1
    elif change == "missing_cell":
        value["missing_or_unexecuted"][0]["config_id"] = "unplanned"
    else:
        value["in_flight"] = ReservedAttempt(run_id="reserved", trace_id="reserved-trace",
            config_id="unplanned", retry_of_run_id=None, usage=_unknown_usage()).model_dump(mode="json")
    with pytest.raises(ValidationError):
        CommonExportManifest.model_validate(value)


def test_manifest_exact_reader_rejects_nonobjects():
    with pytest.raises(TypeError):
        parse_common_manifest([])


@pytest.mark.parametrize("fault", ["duplicate", "unknown_config", "trace_collision", "orphan_retry", "retry_after_success",
    "reserved_id_collision", "usage_on_unfinished_run", "wrong_reservation_parent"])
async def test_counts_and_reservations_follow_the_retry_chain(fault):
    from dataclasses import replace

    from test_batch_archive_validation import selected
    from test_raw_evidence_workflow import ProcedureSampleReplies, installed

    from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
    from incident_platform.experiments.runs.paired_execution import _unknown_usage
    from incident_platform.experiments.runs.run_tool_cases import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.tool_run_archive import check_attempts
    from incident_platform.inference.model import Measurement

    config, plan = selected()
    env, _ = installed(ProcedureSampleReplies())
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    attempts, reservation = (original,), None
    if fault == "duplicate":
        attempts = (original, original)
    elif fault == "unknown_config":
        attempts = (replace(original, record=original.record.model_copy(update={"config_id": "unknown"})),)
    elif fault == "trace_collision":
        attempts = (replace(original, ingestion_trace=original.action_trace),)
    elif fault == "orphan_retry":
        attempts = (replace(original, record=original.record.model_copy(update={"retry_of_run_id": "unknown"})),)
    elif fault == "retry_after_success":
        second = replace(original, record=original.record.model_copy(update={"run_id": "second", "retry_of_run_id": original.record.run_id}),
            action_trace=original.action_trace.model_copy(update={"trace_id": "second-trace"}),
            ingestion_trace=original.ingestion_trace.model_copy(update={"trace_id": "second-ingestion"}))
        attempts = (original, second)
    else:
        reservation = ReservedAttempt(run_id="reserved-run", trace_id="reserved-trace", config_id=config.config_id,
            retry_of_run_id=None, usage=_unknown_usage())
        if fault == "reserved_id_collision":
            reservation = reservation.model_copy(update={"run_id": original.record.run_id})
        elif fault == "usage_on_unfinished_run":
            reservation = reservation.model_copy(update={"usage": reservation.usage.model_copy(update={"llm_calls": Measurement.reported(0)})})
    with pytest.raises(ExportIntegrityError):
        check_attempts(plan, attempts, reservation)
