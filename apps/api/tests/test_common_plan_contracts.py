"""Complete planned denominators and effective-value parity are mandatory."""

import pytest
from pydantic import ValidationError
from test_common_runner import EngineeringReplies, installed
from tool_execution_fixtures import configured

from incident_platform.experiments.common_archive import write_common_export
from incident_platform.experiments.common_plan import (
    CommonExportManifest,
    FrozenCommonPlan,
    parse_common_manifest,
)
from incident_platform.experiments.output_execution_records import ExperimentConfigV5
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt


@pytest.mark.parametrize("change", ["duplicate_id", "batch", "duplicate_cell", "resources", "source", "prompt"])
def test_matrix_rejects_incompatible_or_duplicate_cells(change):
    first, _ = configured("B1")
    second, _ = configured("B2")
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
        FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(first, ExperimentConfigV5.model_validate(value)))


@pytest.mark.parametrize("change", ["batch", "denominator", "duplicate_refs", "parent", "missing_cell", "reservation"])
async def test_manifest_keeps_every_planned_cell_and_exact_chain(change, tmp_path):
    config, _ = configured()
    env, _ = installed(EngineeringReplies())
    plan = FrozenCommonPlan(policy_version="common-output3-matrix-r1", configs=(config,))
    actual = await write_common_export(tmp_path / "empty", plan=plan, attempts=(), environment=env,
        export_id="empty-original", created_at=env.clock().isoformat())
    value = actual.manifest.model_dump(mode="json")
    if change == "batch":
        value["batch_id"] = "different-batch"
    elif change == "denominator":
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
    "pending_collision", "pending_measured", "pending_wrong_parent"])
async def test_attempt_denominator_and_reservations_preserve_exact_retry_lineage(fault):
    from dataclasses import replace

    from test_common_archive_boundaries import selected
    from test_common_runner import EngineeringReplies, installed

    from incident_platform.experiments.common_archive import check_attempts
    from incident_platform.experiments.common_runner import (
        InMemoryCommonAttemptLog,
        run_common_attempt,
    )
    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt
    from incident_platform.inference.model import Measurement

    config, plan = selected()
    env, _ = installed(EngineeringReplies())
    original = await run_common_attempt(config, env, InMemoryCommonAttemptLog())
    attempts, pending = (original,), None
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
        pending = ReservedAttempt(run_id="pending", trace_id="pending-trace", config_id=config.config_id,
            retry_of_run_id=None, usage=_unknown_usage())
        if fault == "pending_collision":
            pending = pending.model_copy(update={"run_id": original.record.run_id})
        elif fault == "pending_measured":
            pending = pending.model_copy(update={"usage": pending.usage.model_copy(update={"llm_calls": Measurement.reported(0)})})
    with pytest.raises(ExportIntegrityError):
        check_attempts(plan, attempts, pending)
