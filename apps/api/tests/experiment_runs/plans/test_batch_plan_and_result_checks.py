"""Pure native matrix and final-observation boundaries; no source authority claimed."""

import asyncio
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest
from batch_cases import configured
from pydantic import ValidationError
from test_batch_checkpoint_recovery import execution
from test_batch_checkpoint_recovery import installed as checkpoint_installed
from test_inference_port import make_request

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.experiments.inputs.benchmark_hashes import (
    hash_benchmark_comparison_settings,
    hash_benchmark_config,
)
from incident_platform.experiments.inputs.benchmark_plan import (
    BenchmarkManifest,
    BenchmarkPlan,
    UnfinishedBenchmarkAttempt,
    load_benchmark_manifest,
)
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkRunSettings,
    load_model_benchmark_settings_json,
    parse_model_benchmark_settings,
)
from incident_platform.experiments.runs.finish_case import (
    DECISION_SAVE_CANCELLED,
    DECISION_SAVE_FAILED,
    DECISION_SAVE_RUNNING,
    DECISION_SAVE_UNRESOLVED,
    FINISH_TIME_UNAVAILABLE,
    RUN_FINISH_RECORD,
    CheckpointFinishRequest,
    RunFinishRecord,
    RunFinishResult,
    run_and_save_last_step,
)
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.benchmark_records import (
    ModelBenchmarkRunRecord,
    load_model_benchmark_record_json,
)
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_COMPLETED,
    RUN_FAILED,
    SEED_UNKNOWN,
    ArtifactRefs,
)
from incident_platform.inference.model import Measurement
from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    STORAGE_CLEANUP_FAILED,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import ModelBenchmarkSettingsReference

STAMP = "2026-01-01T00:00:00.000000Z"


@pytest.fixture(scope="module")
def configurations() -> tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings]:
    return configured(B1)[0], configured(B2)[0]


def test_matched_plan_keeps_input_formats_and_matching_settings(
    configurations: tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings],
) -> None:
    raw, state = configurations
    original = raw.model_dump_json(), state.model_dump_json()
    plan = BenchmarkPlan(policy_version="matched-run-plan", configs=(raw, state))
    assert len(plan.configs) == 2
    assert hash_benchmark_config(raw) != hash_benchmark_config(state)
    assert hash_benchmark_comparison_settings(raw) == hash_benchmark_comparison_settings(state)
    assert raw.configuration_specific.initial_state_declarations is None
    assert state.configuration_specific.initial_state_declarations is not None
    assert (raw.model_dump_json(), state.model_dump_json()) == original


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("duplicate_id", "configurations must be distinct"),
        ("duplicate_cell", "matrix cell cannot repeat"),
        ("suite", "one suite and batch"),
        ("batch", "one suite and batch"),
        ("common", "share all actual common"),
        ("instructions", "single-agent instructions"),
    ],
)
def test_matrix_rejects_duplicate_or_mismatched_effective_cells(
    configurations: tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings],
    fault: str,
    reason: str,
) -> None:
    raw, state = configurations
    right = state.model_dump(mode="json")
    if fault == "duplicate_id":
        right["config_id"] = raw.config_id
    elif fault == "duplicate_cell":
        right = raw.model_dump(mode="json")
        right["config_id"] = "different-id-same-cell"
    elif fault in {"suite", "batch"}:
        right[f"{fault}_id"] = "different"
    elif fault == "common":
        right["common_factors"]["evaluation"] = {
            "status": "unresolved",
            "identity": None,
            "version": None,
            "reason": "different",
        }
    else:
        right["configuration_specific"]["resources"]["instructions"] = "Different instructions."
    with pytest.raises(ValidationError, match=reason):
        BenchmarkPlan(policy_version="matched-run-plan", configs=(raw, right))


@pytest.mark.parametrize("fault", ["envelope", "representation", "seed", "catalog", "max_calls"])
def test_config_reader_rejects_semantic_drift_without_repair(
    configurations: tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings],
    fault: str,
) -> None:
    value = configurations[0].model_dump(mode="json")
    before = deepcopy(value)
    if fault == "envelope":
        value["schema_version"] = "unexpected_format"
    elif fault == "representation":
        value["configuration"] = B2
    elif fault == "seed":
        value["common_factors"]["inference"]["settings"]["seed"] = 123
    elif fault == "catalog":
        value["common_factors"]["tool_registry"]["version"] = "uninstalled"
    else:
        value["common_factors"]["resources"]["max_calls"] += 1
    submitted = deepcopy(value)
    with pytest.raises(ValidationError):
        parse_model_benchmark_settings(value)
    assert value == submitted and value != before


@pytest.mark.parametrize("raw", ["null", "[]", "12", '"config"'])
def test_config_json_requires_an_exact_object(raw: str) -> None:
    with pytest.raises(TypeError, match="object"):
        load_model_benchmark_settings_json(raw)


@pytest.fixture(scope="module")
def finish_started(
    configurations: tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings],
) -> RunFinishRecord:
    config = configurations[1]
    digest = StateHashRef(
        value="0" * 64, hash_algorithm="sha-256", json_format="rfc8785"
    )
    basis = StateBinding(
        schema_id="incident_state",
        run_id="run",
        incident_id="incident",
        state_version=2,
        state_hash=digest,
    )
    return RunFinishRecord(
        schema_id=RUN_FINISH_RECORD,
        action_id="final-action",
        run_id=basis.run_id,
        trace_id="trace",
        incident_id=basis.incident_id,
        config=ModelBenchmarkSettingsReference(config_id=config.config_id,
            config_hash=config.config_hash,
        ),
        operation="submit",
        selector=CheckpointFinishRequest(
            schema_id="checkpoint_finish_request",
            service_id="sample-run-store",
            run_id=basis.run_id,
            checkpoint_sequence=2,
            checkpoint_hash=digest,
        ),
        acceptance_basis=basis,
        status=DECISION_SAVE_RUNNING,
        started_at=STAMP,
        finished_at=None,
        duration_ms=Measurement.unavailable("not-finished"),
        timing_unavailable_reason="not-finished",
        request=None,
        outcome=None,
        error_code=None,
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("run", "another run or incident"),
        ("completed", "needs the result returned"),
        ("finished", "Only a finished step"),
        ("timing", "time is unavailable"),
        ("operation", "operation"),
        ("old field", "schema_version"),
    ],
)
def test_finish_record_rejects_wrong_status_or_run(
    finish_started: RunFinishRecord,
    fault: str,
    reason: str,
) -> None:
    value = finish_started.model_dump(mode="json")
    if fault == "run":
        value["run_id"] = "other-run"
    elif fault == "completed":
        value["status"] = "completed"
    elif fault == "finished":
        value["finished_at"] = STAMP
    elif fault == "operation":
        value["operation"] = "check"
    elif fault == "old field":
        value["schema_version"] = "unexpected_format"
    else:
        value["timing_unavailable_reason"] = None
    with pytest.raises(ValidationError, match=reason):
        RunFinishRecord.model_validate(value)


@pytest.mark.parametrize("status", [DECISION_SAVE_RUNNING, DECISION_SAVE_FAILED, DECISION_SAVE_CANCELLED, DECISION_SAVE_UNRESOLVED])
def test_unsaved_final_step_keeps_its_target(
    finish_started: RunFinishRecord, status: str,
) -> None:
    value = finish_started.model_dump(mode="json")
    value["status"] = status
    value["selector"]["run_id"] = "unsuccessful-run-selection"
    saved = RunFinishRecord.model_validate(value)
    assert saved.model_dump(mode="json") == value


@pytest.mark.parametrize(
    "kind,status,code",
    [
        ("failure", DECISION_SAVE_FAILED, "RUN_FINISH_FAILED"),
        ("unknown", "unresolved", "RUN_FINISH_STATUS_UNKNOWN"),
        ("cancel", DECISION_SAVE_CANCELLED, "RUN_FINISH_CANCELLED"),
        ("cancel-unknown", "unresolved", "RUN_FINISH_STATUS_UNKNOWN"),
        ("cleanup", "unresolved", "RUN_FINISH_STATUS_UNKNOWN"),
    ],
)
async def test_finish_failure_observation_keeps_original_error_and_basis(
    finish_started: RunFinishRecord,
    kind: str,
    status: str,
    code: str,
) -> None:
    error = {
        "failure": RuntimeError("source failure"),
        "unknown": CommitOutcomeUnknown(),
        "cancel": asyncio.CancelledError(),
        "cancel-unknown": asyncio.CancelledError(),
        "cleanup": PersistenceError(STORAGE_CLEANUP_FAILED, "cleanup unresolved"),
    }[kind]
    if kind == "cancel-unknown":
        error.add_note(COMMIT_OUTCOME_UNKNOWN)
    records: list[RunFinishRecord] = []
    ticks = iter((1.0, 1.25))

    async def invoke() -> RunFinishResult:
        assert records == [finish_started]
        raise error

    async def save_action(record: RunFinishRecord) -> None:
        records.append(record)

    with pytest.raises(type(error)) as caught:
        await run_and_save_last_step(
            finish_started,
            invoke=invoke,
            save_action=save_action,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: next(ticks),
        )
    assert caught.value is error
    assert len(records) == 2 and records[-1].status == status
    assert records[-1].error_code == code and records[-1].outcome is None
    assert records[-1].acceptance_basis == finish_started.acceptance_basis
    assert records[-1].duration_ms.value == 250


@pytest.mark.parametrize("elapsed", [float("nan"), float("inf"), -1.0])
async def test_bad_finish_clock_keeps_failure_with_unavailable_duration(
    finish_started: RunFinishRecord,
    elapsed: float,
) -> None:
    records: list[RunFinishRecord] = []
    ticks = iter((1.0, elapsed))

    async def invoke() -> RunFinishResult:
        raise RuntimeError("original")

    async def save_action(record: RunFinishRecord) -> None:
        records.append(record)

    with pytest.raises(RuntimeError, match="original"):
        await run_and_save_last_step(
            finish_started,
            invoke=invoke,
            save_action=save_action,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: next(ticks),
        )
    assert records[-1].duration_ms.value is None
    assert records[-1].timing_unavailable_reason == FINISH_TIME_UNAVAILABLE
    assert records[-1].finished_at is None


@pytest.mark.parametrize("fail_at", [1, 2])
async def test_decision_publication_failure_never_dispatches_or_masks_original(
    finish_started: RunFinishRecord,
    fail_at: int,
) -> None:
    publications = 0
    calls = 0
    source_error = RuntimeError("original source failure")

    async def invoke() -> RunFinishResult:
        nonlocal calls
        calls += 1
        raise source_error

    async def save_action(record: RunFinishRecord) -> None:
        nonlocal publications
        publications += 1
        if publications == fail_at:
            raise ValueError("publication failed")

    with pytest.raises(ValueError if fail_at == 1 else RuntimeError) as caught:
        await run_and_save_last_step(
            finish_started,
            invoke=invoke,
            save_action=save_action,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: 1.0,
        )
    assert calls == fail_at - 1
    if fail_at == 2:
        assert caught.value is source_error
        assert any("final step record could not be saved" in note for note in caught.value.__notes__)


@pytest.fixture(scope="module")
def failed_run(
    configurations: tuple[ModelBenchmarkRunSettings, ModelBenchmarkRunSettings],
) -> ModelBenchmarkRunRecord:
    config = configurations[0]
    case = config.scenario
    return ModelBenchmarkRunRecord(
        schema_id="model_test_run",
        run_id="run",
        config_id=config.config_id,
        suite_id=config.suite_id,
        batch_id=config.batch_id,
        configuration=B1,
        run_method="single_agent_with_sources",
        config_hash=config.config_hash,
        comparison_inputs_hash=config.comparison_inputs_hash,
        scenario_id=case.scenario_id,
        scenario_input_id=case.scenario_input_id,
        scenario_instance_id=case.scenario_instance_id,
        evidence_variant=case.evidence_variant,
        repetition_index=1,
        seed=None,
        seed_support=SEED_UNKNOWN,
        trace_id="trace",
        incident_id="incident",
        started_at=STAMP,
        finished_at=STAMP,
        duration_ms=0,
        execution_status=RUN_FAILED,
        final_outcome=None,
        failure_class="provider_error",
        failure_details={"reason": "synthetic"},
        retry_of_run_id=None,
        artifact_refs=ArtifactRefs(raw_output=None, validated_output=None, trace="traces/run.json"),
        usage=_unknown_usage(),
        final_basis=None,
        acceptance_basis=None,
        finish_attempts=(),
        state_commit_status=NO_STATE_TO_SAVE,
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("failure_details", "failure metadata"),
        ("failure_class", "failure class"),
        ("final_outcome", "only completed"),
        ("retry", "retry itself"),
        ("seed", "effective seed"),
        ("raw_commit", "Only B1 uses the status"),
        ("raw_state", "actual representation"),
        ("raw_decision", "B1 cannot use a final decision command"),
        ("uncertain_basis", "uncertain State"),
        ("rebound_acceptance", "The saved output check needs"),
        ("duplicate_decision", "inventory cannot repeat"),
        ("completed_without_basis", "confirmed final input basis"),
        ("completed_in_process", "original persistent state store"),
    ],
)
def test_run_record_checks_completion_seed_and_final_result_source(
    failed_run: ModelBenchmarkRunRecord,
    finish_started: RunFinishRecord,
    fault: str,
    reason: str,
) -> None:
    value = failed_run.model_dump(mode="json")
    basis = {"kind": "state", "state": finish_started.acceptance_basis.model_dump(mode="json")}
    if fault == "failure_details":
        value["failure_details"] = None
    elif fault == "failure_class":
        value["failure_class"] = "timeout"
    elif fault == "final_outcome":
        value["final_outcome"] = "human_handoff"
    elif fault == "retry":
        value["retry_of_run_id"] = value["run_id"]
    elif fault == "seed":
        value["seed"] = 7
    elif fault == "raw_commit":
        value["state_commit_status"] = "not_started"
    elif fault == "raw_state":
        value["final_basis"] = basis
    elif fault == "raw_decision":
        value["finish_attempts"] = ["decision/action.json"]
    else:
        value.update(configuration=B2, state_commit_status="confirmed_durable", final_basis=basis)
        if fault == "uncertain_basis":
            value["state_commit_status"] = "unresolved"
        elif fault == "rebound_acceptance":
            value["acceptance_basis"] = deepcopy(basis)
            value["acceptance_basis"]["state"]["state_version"] += 1
        elif fault == "duplicate_decision":
            value["finish_attempts"] = ["decision/action.json"] * 2
        else:
            value.update(
                execution_status=RUN_COMPLETED,
                failure_class=None,
                failure_details=None,
                final_outcome=INFORMATION_REQUIRED,
            )
            if fault == "completed_without_basis":
                value["final_basis"] = None
            else:
                value["state_commit_status"] = "confirmed_in_process"
    with pytest.raises(ValidationError, match=reason):
        ModelBenchmarkRunRecord.model_validate(value)


def test_model_test_run_keeps_unknown_measurements_and_rejects_old_fields(
    failed_run: ModelBenchmarkRunRecord,
) -> None:
    restored = load_model_benchmark_record_json(failed_run.model_dump_json())
    assert restored == failed_run and restored.usage.llm_calls.value is None
    assert "schema_version" not in restored.model_dump()
    changed = failed_run.model_dump(mode="json") | {"schema_version": "unexpected_format"}
    with pytest.raises(ValidationError, match="schema_version"):
        load_model_benchmark_record_json(json.dumps(changed))
    with pytest.raises(TypeError, match="object"):
        load_model_benchmark_record_json("[]")


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("suite", "complete saved plan"),
        ("planned_count", "every original planned cell"),
        ("parent", "sequence and parent"),
        ("repeated_run", "inventory cannot repeat"),
        ("missing_config", "missing cell is outside"),
        ("outside_plan_reservation", "unfinished attempt is outside"),
    ],
)
async def test_manifest_requires_exact_plan_and_nonduplicated_inventory(
    tmp_path: Path,
    fault: str,
    reason: str,
) -> None:
    _plan, _source, _benchmark, initial, _parent, unfinished_attempt = await checkpoint_installed(tmp_path)
    value = initial.manifest.model_dump(mode="json")
    if fault == "suite":
        value["suite_id"] = "other-suite"
    elif fault == "planned_count":
        value["planned_run_count"] += 1
    elif fault == "parent":
        value["parent_manifest_sha256"] = "a" * 64
    elif fault == "repeated_run":
        value["runs"] = ["runs/one.json"] * 2
    elif fault == "missing_config":
        value["missing_or_unexecuted"][0]["config_id"] = "unplanned"
    else:
        value["in_flight"] = unfinished_attempt.model_dump(mode="json")
        value["in_flight"]["reservation"]["config_id"] = "unplanned"
    with pytest.raises(ValidationError, match=reason):
        BenchmarkManifest.model_validate(value)


@pytest.mark.parametrize("field", ["run_id", "trace_id"])
async def test_unfinished_run_cannot_change_its_reserved_id(
    tmp_path: Path, field: str
) -> None:
    _plan, _source, _benchmark, _initial, _parent, unfinished_attempt = await checkpoint_installed(tmp_path)
    observed = execution(make_request(), ()).model_dump(mode="json")
    observed[field] = "foreign"
    value = unfinished_attempt.model_dump(mode="json")
    value["execution"] = observed
    with pytest.raises(ValidationError, match="execution does not match the reserved attempt"):
        UnfinishedBenchmarkAttempt.model_validate(value)


async def test_manifest_reader_does_not_upgrade_or_repair_claims(tmp_path: Path) -> None:
    _plan, _source, _benchmark, initial, _parent, _unfinished_attempt = await checkpoint_installed(tmp_path)
    assert load_benchmark_manifest(initial.manifest.model_dump_json()) == initial.manifest
    saved = initial.manifest.model_dump(mode="json")
    assert saved["schema_id"] == "model_test_manifest"
    assert "schema_version" not in saved
    with pytest.raises(ValidationError, match="tool_run_manifest"):
        load_benchmark_manifest(json.dumps(saved | {"schema_id": "tool_run_manifest"}))
    with pytest.raises(ValidationError, match="schema_version"):
        load_benchmark_manifest(json.dumps(saved | {"schema_version": "unexpected_format"}))
    with pytest.raises(TypeError, match="object"):
        load_benchmark_manifest("null")
