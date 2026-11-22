"""In-process run-identity preflight; not a published or executed DEV pairing."""

from types import SimpleNamespace

from neutral_matrix_fixtures import matrix

from incident_platform.experiments.b4_native_records import B4NativeConfigV7, B4NativeRunV7
from incident_platform.experiments.b4_run_pair import inspect_b3_b4_run_pair
from incident_platform.experiments.benchmark_run_record import RunRecordV6


def _records(monkeypatch):
    plan, _ = matrix()
    b3 = next(config for config in plan.configs if config.configuration == "B3")
    b4 = SimpleNamespace(
        reference_b3=b3,
        config_id="native-b4-config",
        config_hash="native-b4-hash",
        shared_factors_fingerprint=b3.shared_factors_fingerprint,
        workflow_profile=SimpleNamespace(
            adaptive=SimpleNamespace(episode=b3.configuration_specific.profile),
        ),
    )
    monkeypatch.setattr(B4NativeConfigV7, "model_validate", lambda value: value)
    # Focus on the run join. Each exact-version wire decoder has its own tests;
    # no provider or State engine runs in this fixture.
    monkeypatch.setattr(RunRecordV6, "model_validate", lambda value: value)
    monkeypatch.setattr(B4NativeRunV7, "model_validate", lambda value: value)
    b3_run = SimpleNamespace(
        run_id="b3-attempt",
        configuration="B3", config_id=b3.config_id,
        config_hash=b3.config_hash,
        shared_factors_fingerprint=b3.shared_factors_fingerprint,
        suite_id=b3.suite_id, batch_id=b3.batch_id,
        repetition_index=b3.repetition_index,
        scenario_id=b3.scenario.scenario_id,
        scenario_version=b3.scenario.scenario_version,
        scenario_instance_id=b3.scenario.scenario_instance_id,
        evidence_variant=b3.scenario.evidence_variant,
        seed=b3.randomness.requested_seed, execution_status="failed",
    )
    b4_run = SimpleNamespace(
        run_id="b4-attempt", configuration="B4",
        config_id=b4.config_id, config_hash=b4.config_hash,
        workflow_disposition="ingestion_failed",
    )
    return b3, b4, b3_run, b4_run


def test_original_failure_runs_are_still_structurally_pairable(monkeypatch) -> None:
    b3, b4, left, right = _records(monkeypatch)
    result = inspect_b3_b4_run_pair(
        b3, b4, b3_run=left, b4_run=right,
    )
    assert result.status == "inputs_aligned"
    assert result.mismatched_fields == ()
    assert result.b3_execution_status == "failed"
    assert result.b4_workflow_disposition == "ingestion_failed"
    assert result.publication_status == "unverified"


def test_missing_attempt_does_not_become_an_imaginary_pair(monkeypatch) -> None:
    b3, b4, _, right = _records(monkeypatch)
    result = inspect_b3_b4_run_pair(
        b3, b4, b3_run=None, b4_run=right,
    )
    assert result.status == "missing_attempt"
    assert result.missing_configurations == ("B3",)
    assert result.b3_execution_status is None


def test_run_drift_and_shared_execution_identity_fail_closed(monkeypatch) -> None:
    b3, b4, left, right = _records(monkeypatch)
    left.seed = 999
    right.run_id = left.run_id
    right.config_id = "another-config"
    result = inspect_b3_b4_run_pair(
        b3, b4, b3_run=left, b4_run=right,
    )
    assert result.status == "not_comparable"
    assert "b3_run.seed" in result.mismatched_fields
    assert "b4_run.config_id" in result.mismatched_fields
    assert "run_id_not_independent" in result.mismatched_fields
