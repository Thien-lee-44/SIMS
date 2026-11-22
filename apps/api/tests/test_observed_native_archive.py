"""Archive tampering/retry boundaries with synthetic records and explicit owner tripwires."""

from dataclasses import replace
from hashlib import sha256

import pytest
import rfc8785
from observed_native_fixtures import ROOT, observed_plan_pair, observed_template

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.experiments.observed_native_archive import (
    ObservedNativeAttempt, _check_b3_reference, inspect_observed_archive,
    observed_usage, write_observed_archive,
)
from incident_platform.experiments.observed_native_records import ObservedNativePlan, ObservedNativeRun
from incident_platform.tracing.model import ConfigRefV8, TraceRecordV8


def selected():
    full, _ = observed_plan_pair()
    config = full.configs[0]
    plan = ObservedNativePlan(schema_id="observed_native_plan", schema_version="1.0.0", configs=(config,))
    original = next(case.scenario for case in load_dev30_catalog(ROOT)
                    if case.case_id == config.scenario.scenario_instance_id)
    return config, plan, original


def failed_attempt(config, original):
    record = ObservedNativeRun(schema_id="run_record", schema_version="8.0.0",
        run_id="synthetic-failed-run", config_id=config.config_id, config_hash=config.config_hash,
        shared_factors_fingerprint=config.shared_factors_fingerprint,
        suite_id=config.suite_id, batch_id=config.batch_id, configuration=config.configuration,
        dt_condition=config.dt_condition, scenario_id=original.scenario_id,
        scenario_version=original.scenario_version, scenario_instance_id=original.scenario_instance_id,
        evidence_variant=original.evidence_variant, repetition_index=config.repetition_index,
        trace_id="synthetic-action", ingestion_trace_id="synthetic-ingestion", incident_id="synthetic-incident",
        role_execution_id=None, terminal_command_id=None, reference_b3_run_id=None, retry_of_run_id=None,
        seed=None, seed_support="unknown", started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:01Z", duration_ms=1000,
        execution_status="failed", failure_class="runner_error", failure_details={"stage": "ingestion"},
        terminal_outcome=None, state_commit_status="not_applicable", final_basis=None, acceptance_basis=None,
        usage=observed_usage((), ()))

    def trace(trace_id):
        return TraceRecordV8(schema_id="trace_record", schema_version="8.0.0",
            run_id=record.run_id, trace_id=trace_id, incident_id=record.incident_id,
            config=ConfigRefV8(schema_id="experiment_config", schema_version="8.0.0",
                               config_id=config.config_id, config_hash=config.config_hash),
            retry_of_run_id=None, capture_status="sealed", limits=config.common_factors.trace_limits, events=())

    return ObservedNativeAttempt(record, original, trace(record.trace_id), trace(record.ingestion_trace_id),
                                 (), (), (), None, {}, {}, {})


async def test_empty_archive_keeps_the_planned_missing_cell_without_inventing_an_attempt(tmp_path):
    _config, plan, original = selected()

    async def no_owner_calls(config, attempt):
        raise AssertionError("empty archive cannot invent an ownership claim")

    view = await write_observed_archive(tmp_path / "empty", plan=plan, attempts=(),
        source=lambda config: original, verify_owned_artifacts=no_owner_calls,
        export_id="empty", created_at="2026-01-01T00:00:00Z")
    assert not view.attempts
    assert tuple(item.config_id for item in view.manifest.missing_or_unexecuted) == (plan.configs[0].config_id,)
    assert view.manifest.total_attempt_usage.agent_calls.value == 0


async def test_self_consistent_hashes_do_not_replace_independent_original_owner_proof(tmp_path):
    config, plan, original = selected()
    original_attempt = failed_attempt(config, original)
    inspected = []

    async def original_owner(selected_config, actual):
        assert selected_config == config
        inspected.append(actual.record.run_id)
        if actual.record.failure_details != original_attempt.record.failure_details:
            raise ValueError("not the original private owner observation")

    directory = tmp_path / "attempt"
    await write_observed_archive(directory, plan=plan, attempts=(original_attempt,),
        source=lambda config: original, verify_owned_artifacts=original_owner,
        export_id="one-attempt", created_at="2026-01-01T00:00:01Z")
    assert inspected == [original_attempt.record.run_id]
    manifest = strict_json_loads((directory / "manifest.json").read_bytes())
    path = manifest["runs"][0]
    payload = strict_json_loads((directory / path).read_bytes())
    payload["record"]["failure_details"] = {"stage": "invented"}
    raw = rfc8785.dumps(payload)
    (directory / path).write_bytes(raw)
    for entry in manifest["artifact_index"]:
        if entry["path"] == path:
            entry["sha256"] = sha256(raw).hexdigest()
    (directory / "manifest.json").write_bytes(rfc8785.dumps(manifest))
    with pytest.raises(ValueError, match="original private owner"):
        await inspect_observed_archive(directory, expected_plan=plan, source=lambda config: original,
                                       verify_owned_artifacts=original_owner)


def test_unobserved_seed_and_reverse_timestamps_cannot_be_claimed_from_a_failed_attempt():
    config, _plan, original = selected()
    attempt = failed_attempt(config, original)
    with pytest.raises(ValueError, match="before its original start"):
        ObservedNativeRun.model_validate(attempt.record.model_copy(update={"finished_at": "2025-01-01T00:00:00Z"}))
    from incident_platform.experiments.observed_native_archive import _check_attempt

    changed = replace(attempt, record=attempt.record.model_copy(update={"seed": 91, "seed_support": "supported"}))
    with pytest.raises(ValueError, match="original final call observation"):
        _check_attempt(config, changed, original)


def test_b4_cannot_reference_a_missing_or_unresolved_b3_tip():
    plan, _ = observed_plan_pair()
    b4 = next(config for config in plan.configs if config.configuration == "B4")
    with pytest.raises(ValueError, match="earlier resolved same-condition B3 tip"):
        _check_b3_reference(b4, "invented-b3", {})


async def test_authenticated_exact_prefix_skips_repeated_settled_owner_proof(tmp_path):
    from incident_platform.experiments.observed_native_archive import _inspect_observed_archive

    config, plan, original = selected()
    attempt = failed_attempt(config, original)
    calls = []

    async def owner(_config, actual):
        calls.append(actual.record.run_id)

    async def write(directory, sequence, parent=None):
        return await write_observed_archive(directory, plan=plan, attempts=(attempt,),
            source=lambda _config: original, verify_owned_artifacts=owner,
            export_id=f"attempt-{sequence}", created_at="2026-01-01T00:00:01Z",
            checkpoint_sequence=sequence, parent_manifest_sha256=parent)

    first, successor = tmp_path / "first", tmp_path / "successor"
    await write(first, 0)
    await write(successor, 1, sha256((first / "manifest.json").read_bytes()).hexdigest())
    calls.clear()
    parent = await inspect_observed_archive(first, expected_plan=plan,
        source=lambda _config: original, verify_owned_artifacts=owner)
    checked = await _inspect_observed_archive(successor, expected_plan=plan,
        source=lambda _config: original, verify_owned_artifacts=owner,
        authenticated_parent=parent, reverify_unresolved_parent=True)
    assert checked.attempts == parent.attempts
    assert calls == [attempt.record.run_id]

    await inspect_observed_archive(successor, expected_plan=plan,
        source=lambda _config: original, verify_owned_artifacts=owner)
    assert calls == [attempt.record.run_id, attempt.record.run_id]


def test_standalone_b4_capture_cannot_enter_native_archive_as_official_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.contracts.errors import ArtifactRejectedError
    from incident_platform.experiments import observed_native_plan as plan_module
    from incident_platform.experiments.observed_native_archive import _check_attempt
    from incident_platform.experiments.observed_native_records import ObservedB4DiagnosticRun

    case = load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan, _ = plan_module.build_observed_plans(ROOT, observed_template())
    config = next(config for config in plan.configs if config.configuration == "B1")
    b4 = next(config for config in plan.configs if config.configuration == "B4")
    original = case.scenario
    fixture = failed_attempt(config, original)
    record = fixture.record.model_dump(mode="json")
    diagnostic = ObservedB4DiagnosticRun.model_validate({
        **record,
        "schema_id": "observed_b4_diagnostic_run",
        "schema_version": "1.0.0",
        "configuration": "B4",
        "state_commit_status": "not_started",
    })
    with pytest.raises(ArtifactRejectedError):
        _check_attempt(b4, replace(fixture, record=diagnostic), original)
    with pytest.raises(ValueError, match="retain its original same-condition B3 attempt"):
        ObservedNativeRun.model_validate({
            **diagnostic.model_dump(mode="json"), "schema_id": "run_record", "schema_version": "8.0.0",
        })
    with pytest.raises(ValueError, match="cannot bind a B3 run"):
        ObservedB4DiagnosticRun.model_validate({
            **diagnostic.model_dump(mode="json"), "reference_b3_run_id": "invented-b3",
        })
