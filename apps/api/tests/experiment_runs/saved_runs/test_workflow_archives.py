"""Archive tampering and retries with in-memory run records."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import rfc8785
from workflow_plan_setup import ROOT, observed_plan_pair, observed_template

from incident_platform.contracts.baselines import B1, B4
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.settings import ObservedNativePlan, ObservedNativeRun
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
    load_saved_run,
    observed_usage,
    save_run,
)
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_FAILED,
    SEED_SUPPORTED,
    SEED_UNKNOWN,
)
from incident_platform.tracing.model import CampaignSettingsReference, CampaignTrace


def selected():
    full, _ = observed_plan_pair()
    config = full.configs[0]
    plan = ObservedNativePlan(schema_id="comparison_plan", configs=(config,))
    original = next(case.scenario for case in load_comparison_cases(ROOT)
                    if case.case_id == config.scenario.scenario_instance_id)
    return config, plan, original


def failed_attempt(config, original):
    record = ObservedNativeRun(schema_id="comparison_run",
        run_id="synthetic-failed-run", config_id=config.config_id, config_hash=config.config_hash,
        comparison_inputs_hash=config.comparison_inputs_hash,
        suite_id=config.suite_id, batch_id=config.batch_id, configuration=config.configuration,
        dt_condition=config.dt_condition, scenario_id=original.scenario_id,
        scenario_input_id=original.scenario_input_id, scenario_instance_id=original.scenario_instance_id,
        evidence_variant=original.evidence_variant, repetition_index=config.repetition_index,
        trace_id="synthetic-action", ingestion_trace_id="synthetic-ingestion", incident_id="synthetic-incident",
        role_execution_id=None, decision_command_id=None, retry_of_run_id=None,
        seed=None, seed_support=SEED_UNKNOWN, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:01Z", duration_ms=1000,
        execution_status=RUN_FAILED, failure_class="runner_error", failure_details={"stage": "ingestion"},
        final_outcome=None, state_commit_status=NO_STATE_TO_SAVE, final_basis=None, acceptance_basis=None,
        usage=observed_usage((), ()))

    def trace(trace_id):
        return CampaignTrace(schema_id="comparison_trace",
            run_id=record.run_id, trace_id=trace_id, incident_id=record.incident_id,
            config=CampaignSettingsReference(config_id=config.config_id, config_hash=config.config_hash),
            retry_of_run_id=None, trace_status="sealed", limits=config.common_factors.trace_limits, events=())

    return ObservedNativeAttempt(record, original, trace(record.trace_id), trace(record.ingestion_trace_id),
                                 (), (), (), None, {}, {}, {})


async def test_empty_archive_keeps_the_planned_missing_cell_without_inventing_an_attempt(tmp_path):
    _config, plan, original = selected()

    async def unexpected_origin_check(config, attempt):
        raise AssertionError("An empty archive cannot claim a saved result.")

    view = await save_run(tmp_path / "empty", plan=plan, attempts=(),
        source=lambda config: original, check_run_artifacts=unexpected_origin_check,
        export_id="empty", created_at="2026-01-01T00:00:00Z")
    assert not view.attempts
    assert tuple(item.config_id for item in view.manifest.missing_or_unexecuted) == (plan.configs[0].config_id,)
    assert view.manifest.total_attempt_usage.agent_calls.value == 0


async def test_valid_hashes_still_require_proof_from_the_original_run(tmp_path):
    config, plan, original = selected()
    original_attempt = failed_attempt(config, original)
    inspected = []

    async def check_original_run(selected_config, actual):
        assert selected_config == config
        inspected.append(actual.record.run_id)
        if actual.record.failure_details != original_attempt.record.failure_details:
            raise ValueError("differs from the original saved result")

    directory = tmp_path / "attempt"
    await save_run(directory, plan=plan, attempts=(original_attempt,),
        source=lambda config: original, check_run_artifacts=check_original_run,
        export_id="one-attempt", created_at="2026-01-01T00:00:01Z")
    assert inspected == [original_attempt.record.run_id]
    manifest = strict_json_loads((directory / "manifest.json").read_bytes())
    assert manifest["schema_id"] == "comparison_archive"
    assert "schema_version" not in manifest
    path = manifest["runs"][0]
    payload = strict_json_loads((directory / path).read_bytes())
    assert payload["schema_id"] == "comparison_attempt"
    assert "schema_version" not in payload
    assert payload["record"]["schema_id"] == "comparison_run"
    assert "schema_version" not in payload["record"]
    payload["record"]["failure_details"] = {"stage": "invented"}
    raw = rfc8785.dumps(payload)
    (directory / path).write_bytes(raw)
    for entry in manifest["artifact_index"]:
        if entry["path"] == path:
            entry["sha256"] = sha256(raw).hexdigest()
    (directory / "manifest.json").write_bytes(rfc8785.dumps(manifest))
    with pytest.raises(ValueError, match="original saved result"):
        await load_saved_run(directory, expected_plan=plan, source=lambda config: original,
                                       check_run_artifacts=check_original_run)


def test_unobserved_seed_and_reverse_timestamps_cannot_be_claimed_from_a_failed_attempt():
    config, _plan, original = selected()
    attempt = failed_attempt(config, original)
    with pytest.raises(ValueError, match="before its original start"):
        ObservedNativeRun.model_validate(attempt.record.model_copy(update={"finished_at": "2025-01-01T00:00:00Z"}))
    from incident_platform.experiments.storage.archive import _check_attempt

    changed = replace(attempt, record=attempt.record.model_copy(update={"seed": 91, "seed_support": SEED_SUPPORTED}))
    with pytest.raises(ValueError, match="original final call observation"):
        _check_attempt(config, changed, original)


async def test_checked_archive_prefix_skips_repeat_checks_for_finished_runs(tmp_path):
    from incident_platform.experiments.storage.archive import _inspect_observed_archive

    config, plan, original = selected()
    attempt = failed_attempt(config, original)
    calls = []

    async def check_finished_run(_config, actual):
        calls.append(actual.record.run_id)

    async def write(directory, sequence, parent=None):
        return await save_run(directory, plan=plan, attempts=(attempt,),
            source=lambda _config: original, check_run_artifacts=check_finished_run,
            export_id=f"attempt-{sequence}", created_at="2026-01-01T00:00:01Z",
            checkpoint_sequence=sequence, parent_manifest_sha256=parent)

    first, successor = tmp_path / "first", tmp_path / "successor"
    await write(first, 0)
    await write(successor, 1, sha256((first / "manifest.json").read_bytes()).hexdigest())
    calls.clear()
    parent = await load_saved_run(first, expected_plan=plan,
        source=lambda _config: original, check_run_artifacts=check_finished_run)
    checked = await _inspect_observed_archive(successor, expected_plan=plan,
        source=lambda _config: original, check_run_artifacts=check_finished_run,
        authenticated_parent=parent, reverify_unresolved_parent=True)
    assert checked.attempts == parent.attempts
    assert calls == [attempt.record.run_id]

    await load_saved_run(successor, expected_plan=plan,
        source=lambda _config: original, check_run_artifacts=check_finished_run)
    assert calls == [attempt.record.run_id, attempt.record.run_id]


async def test_selected_b4_result_cannot_be_saved_as_a_comparison_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.experiments.inputs import build_plan as plan_module
    from incident_platform.experiments.inputs.settings import SelectedB4Run
    from incident_platform.experiments.storage.archive import _check_attempt

    case = load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_comparison_cases", lambda _root: (case,))
    plan, _ = plan_module.build_observed_plans(ROOT, observed_template())
    config = next(config for config in plan.configs if config.configuration == B1)
    b4 = next(config for config in plan.configs if config.configuration == B4)
    original = case.scenario
    failed_run = failed_attempt(config, original)
    record = failed_run.record.model_dump(mode="json")
    selected = SelectedB4Run.model_validate({
        **record,
        "schema_id": "selected_b4_run",
        "configuration": B4,
        "state_commit_status": "not_started",
    })
    with pytest.raises(ArtifactRejectedError):
        _check_attempt(b4, replace(failed_run, record=selected), original)

    async def verify(_config: object, _attempt: object) -> None:
        pytest.fail("Reject a selected B4 result before checking its source")

    directory = tmp_path / "comparison"
    with pytest.raises(TypeError, match="A selected B4 attempt cannot be saved"):
        await save_run(
            directory, plan=plan, attempts=(replace(failed_run, record=selected),),
            source=lambda _: original, check_run_artifacts=verify,
            export_id="test-comparison", created_at="2026-01-01T00:00:01Z",
        )
    assert not directory.exists()
