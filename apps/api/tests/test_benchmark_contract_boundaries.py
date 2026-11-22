"""Pure native matrix and terminal-observation boundaries; no source authority claimed."""

import asyncio
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest
from neutral_benchmark_fixtures import configured
from pydantic import ValidationError
from test_benchmark_checkpoint import execution
from test_benchmark_checkpoint import installed as checkpoint_installed
from test_inference_port import make_request

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    load_experiment_config_v6_json,
    parse_experiment_config_v6,
)
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_plan import (
    BenchmarkManifest,
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
    load_benchmark_manifest,
)
from incident_platform.experiments.benchmark_run_record import RunRecordV6, load_run_record_v6_json
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.records import ArtifactRefs
from incident_platform.experiments.terminal_action import (
    CommonTerminalRequest,
    TerminalActionRecord,
    TerminalServiceResult,
    observe_terminal_stage,
)
from incident_platform.inference.model import Measurement
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import ConfigRefV6

STAMP = "2026-01-01T00:00:00.000000Z"


@pytest.fixture(scope="module")
def configurations() -> tuple[ExperimentConfigV6, ExperimentConfigV6]:
    return configured("B1")[0], configured("B2")[0]


def test_matched_plan_preserves_representation_difference_and_shared_identity(
    configurations: tuple[ExperimentConfigV6, ExperimentConfigV6],
) -> None:
    raw, state = configurations
    original = raw.model_dump_json(), state.model_dump_json()
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(raw, state))
    assert len(plan.configs) == 2
    assert config_hash_v6(raw) != config_hash_v6(state)
    assert shared_hash_v6(raw) == shared_hash_v6(state)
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
    configurations: tuple[ExperimentConfigV6, ExperimentConfigV6],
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
        FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(raw, right))


@pytest.mark.parametrize("fault", ["envelope", "representation", "seed", "catalog", "bound"])
def test_config_reader_rejects_semantic_drift_without_repair(
    configurations: tuple[ExperimentConfigV6, ExperimentConfigV6],
    fault: str,
) -> None:
    value = configurations[0].model_dump(mode="json")
    before = deepcopy(value)
    if fault == "envelope":
        value["schema_version"] = "6.0.1"
    elif fault == "representation":
        value["configuration"] = "B2"
    elif fault == "seed":
        value["common_factors"]["inference"]["settings"]["seed"] = 123
    elif fault == "catalog":
        value["common_factors"]["tool_registry"]["version"] = "uninstalled"
    else:
        value["common_factors"]["resources"]["max_calls"] += 1
    submitted = deepcopy(value)
    with pytest.raises(EnvelopeError if fault == "envelope" else ValidationError):
        parse_experiment_config_v6(value)
    assert value == submitted and value != before


@pytest.mark.parametrize("raw", ["null", "[]", "12", '"config"'])
def test_config_json_requires_an_exact_object(raw: str) -> None:
    with pytest.raises(TypeError, match="object"):
        load_experiment_config_v6_json(raw)


@pytest.fixture(scope="module")
def terminal_start(
    configurations: tuple[ExperimentConfigV6, ExperimentConfigV6],
) -> TerminalActionRecord:
    config = configurations[1]
    digest = StateHashRef(
        value="0" * 64, hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1"
    )
    basis = StateBinding(
        schema_id="incident_state",
        schema_version="1.0.0",
        run_id="run",
        incident_id="incident",
        state_version=2,
        state_hash=digest,
    )
    return TerminalActionRecord(
        schema_id="terminal_action_record",
        schema_version="1.0.0",
        action_id="terminal-action",
        run_id=basis.run_id,
        trace_id="trace",
        incident_id=basis.incident_id,
        config=ConfigRefV6(
            schema_id="experiment_config",
            schema_version="6.0.0",
            config_id=config.config_id,
            config_hash=config.config_hash,
        ),
        operation="submit",
        selector=CommonTerminalRequest(
            schema_id="common_terminal_request",
            schema_version="1.0.0",
            owner_id="synthetic-owner",
            run_id=basis.run_id,
            checkpoint_sequence=2,
            checkpoint_hash=digest,
        ),
        acceptance_basis=basis,
        status="running",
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
        ("run", "another original active basis"),
        ("completed", "actual returned outcome"),
        ("finished", "running terminal work"),
        ("timing", "explicit reason"),
    ],
)
def test_terminal_observation_rejects_inconsistent_status_or_scope(
    terminal_start: TerminalActionRecord,
    fault: str,
    reason: str,
) -> None:
    value = terminal_start.model_dump(mode="json")
    if fault == "run":
        value["run_id"] = "other-run"
    elif fault == "completed":
        value["status"] = "completed"
    elif fault == "finished":
        value["finished_at"] = STAMP
    else:
        value["timing_unavailable_reason"] = None
    with pytest.raises(ValidationError, match=reason):
        TerminalActionRecord.model_validate(value)


@pytest.mark.parametrize("status", ["running", "failed", "cancelled", "unresolved"])
def test_uncommitted_terminal_observation_retains_attempted_selector(
    terminal_start: TerminalActionRecord, status: str,
) -> None:
    value = terminal_start.model_dump(mode="json")
    value["status"] = status
    value["selector"]["run_id"] = "unsuccessful-run-selection"
    retained = TerminalActionRecord.model_validate(value)
    assert retained.model_dump(mode="json") == value


@pytest.mark.parametrize(
    "kind,status,code",
    [
        ("failure", "failed", "TERMINAL_SERVICE_FAILED"),
        ("unknown", "unresolved", "TERMINAL_COMMIT_UNKNOWN"),
        ("cancel", "cancelled", "TERMINAL_CANCELLED"),
        ("cancel-unknown", "unresolved", "TERMINAL_COMMIT_UNKNOWN"),
        ("cleanup", "unresolved", "TERMINAL_COMMIT_UNKNOWN"),
    ],
)
async def test_terminal_failure_observation_preserves_original_error_and_basis(
    terminal_start: TerminalActionRecord,
    kind: str,
    status: str,
    code: str,
) -> None:
    error = {
        "failure": RuntimeError("source failure"),
        "unknown": CommitOutcomeUnknown(),
        "cancel": asyncio.CancelledError(),
        "cancel-unknown": asyncio.CancelledError(),
        "cleanup": PersistenceError("STORAGE_CLEANUP_FAILED", "cleanup unresolved"),
    }[kind]
    if kind == "cancel-unknown":
        error.add_note("COMMIT_OUTCOME_UNKNOWN")
    records: list[TerminalActionRecord] = []
    ticks = iter((1.0, 1.25))

    async def invoke() -> TerminalServiceResult:
        assert records == [terminal_start]
        raise error

    async def retain(record: TerminalActionRecord) -> None:
        records.append(record)

    with pytest.raises(type(error)) as caught:
        await observe_terminal_stage(
            terminal_start,
            invoke=invoke,
            retain=retain,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: next(ticks),
        )
    assert caught.value is error
    assert len(records) == 2 and records[-1].status == status
    assert records[-1].error_code == code and records[-1].outcome is None
    assert records[-1].acceptance_basis == terminal_start.acceptance_basis
    assert records[-1].duration_ms.value == 250


@pytest.mark.parametrize("elapsed", [float("nan"), float("inf"), -1.0])
async def test_bad_terminal_clock_retains_failure_with_unavailable_duration(
    terminal_start: TerminalActionRecord,
    elapsed: float,
) -> None:
    records: list[TerminalActionRecord] = []
    ticks = iter((1.0, elapsed))

    async def invoke() -> TerminalServiceResult:
        raise RuntimeError("original")

    async def retain(record: TerminalActionRecord) -> None:
        records.append(record)

    with pytest.raises(RuntimeError, match="original"):
        await observe_terminal_stage(
            terminal_start,
            invoke=invoke,
            retain=retain,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: next(ticks),
        )
    assert records[-1].duration_ms.value is None
    assert records[-1].timing_unavailable_reason == "terminal-clock-unavailable"
    assert records[-1].finished_at is None


@pytest.mark.parametrize("fail_at", [1, 2])
async def test_terminal_publication_failure_never_dispatches_or_masks_original(
    terminal_start: TerminalActionRecord,
    fail_at: int,
) -> None:
    publications = 0
    calls = 0
    source_error = RuntimeError("original source failure")

    async def invoke() -> TerminalServiceResult:
        nonlocal calls
        calls += 1
        raise source_error

    async def retain(record: TerminalActionRecord) -> None:
        nonlocal publications
        publications += 1
        if publications == fail_at:
            raise ValueError("publication failed")

    with pytest.raises(ValueError if fail_at == 1 else RuntimeError) as caught:
        await observe_terminal_stage(
            terminal_start,
            invoke=invoke,
            retain=retain,
            clock=lambda: datetime.fromisoformat(STAMP),
            monotonic=lambda: 1.0,
        )
    assert calls == fail_at - 1
    if fail_at == 2:
        assert caught.value is source_error
        assert any("retention unresolved" in note for note in caught.value.__notes__)


@pytest.fixture(scope="module")
def failed_run(
    configurations: tuple[ExperimentConfigV6, ExperimentConfigV6],
) -> RunRecordV6:
    config = configurations[0]
    case = config.scenario
    return RunRecordV6(
        schema_id="run_record",
        schema_version="6.0.0",
        run_id="run",
        config_id=config.config_id,
        suite_id=config.suite_id,
        batch_id=config.batch_id,
        configuration="B1",
        adapter_id="owned-neutral-single-agent",
        adapter_version="1.0.0",
        config_hash=config.config_hash,
        shared_factors_fingerprint=config.shared_factors_fingerprint,
        scenario_id=case.scenario_id,
        scenario_version=case.scenario_version,
        scenario_instance_id=case.scenario_instance_id,
        evidence_variant=case.evidence_variant,
        repetition_index=1,
        seed=None,
        seed_support="unknown",
        trace_id="trace",
        incident_id="incident",
        started_at=STAMP,
        finished_at=STAMP,
        duration_ms=0,
        execution_status="failed",
        terminal_outcome=None,
        failure_class="provider_error",
        failure_details={"reason": "synthetic"},
        retry_of_run_id=None,
        artifact_refs=ArtifactRefs(raw_output=None, validated_output=None, trace="traces/run.json"),
        usage=_unknown_usage(),
        final_basis=None,
        acceptance_basis=None,
        terminal_actions=(),
        state_commit_status="not_applicable",
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("failure_details", "failure metadata"),
        ("failure_class", "failure class"),
        ("terminal_outcome", "only completed"),
        ("retry", "retry itself"),
        ("seed", "effective seed"),
        ("raw_commit", "exactly raw-B1"),
        ("raw_state", "actual representation"),
        ("raw_terminal", "raw B1 cannot"),
        ("uncertain_basis", "uncertain State"),
        ("rebound_acceptance", "original acceptance"),
        ("duplicate_terminal", "inventory cannot repeat"),
        ("completed_without_basis", "confirmed final input basis"),
        ("completed_in_process", "genuine durable State"),
    ],
)
def test_run_record_cannot_invent_completion_seed_or_terminal_ownership(
    failed_run: RunRecordV6,
    terminal_start: TerminalActionRecord,
    fault: str,
    reason: str,
) -> None:
    value = failed_run.model_dump(mode="json")
    basis = {"kind": "state", "state": terminal_start.acceptance_basis.model_dump(mode="json")}
    if fault == "failure_details":
        value["failure_details"] = None
    elif fault == "failure_class":
        value["failure_class"] = "timeout"
    elif fault == "terminal_outcome":
        value["terminal_outcome"] = "human_handoff"
    elif fault == "retry":
        value["retry_of_run_id"] = value["run_id"]
    elif fault == "seed":
        value["seed"] = 7
    elif fault == "raw_commit":
        value["state_commit_status"] = "not_started"
    elif fault == "raw_state":
        value["final_basis"] = basis
    elif fault == "raw_terminal":
        value["terminal_actions"] = ["terminal/action.json"]
    else:
        value.update(configuration="B2", state_commit_status="confirmed_durable", final_basis=basis)
        if fault == "uncertain_basis":
            value["state_commit_status"] = "unresolved"
        elif fault == "rebound_acceptance":
            value["acceptance_basis"] = deepcopy(basis)
            value["acceptance_basis"]["state"]["state_version"] += 1
        elif fault == "duplicate_terminal":
            value["terminal_actions"] = ["terminal/action.json"] * 2
        else:
            value.update(
                execution_status="completed",
                failure_class=None,
                failure_details=None,
                terminal_outcome="information_required",
            )
            if fault == "completed_without_basis":
                value["final_basis"] = None
            else:
                value["state_commit_status"] = "confirmed_in_process"
    with pytest.raises(ValidationError, match=reason):
        RunRecordV6.model_validate(value)


def test_native_run_reader_keeps_unknown_measurements_and_rejects_version_repair(
    failed_run: RunRecordV6,
) -> None:
    restored = load_run_record_v6_json(failed_run.model_dump_json())
    assert restored == failed_run and restored.usage.llm_calls.value is None
    changed = failed_run.model_dump_json().replace('"6.0.0"', '"6.0.1"', 1)
    with pytest.raises(EnvelopeError):
        load_run_record_v6_json(changed)
    with pytest.raises(TypeError, match="object"):
        load_run_record_v6_json("[]")


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("suite", "complete frozen plan"),
        ("planned_count", "every original planned cell"),
        ("parent", "sequence and parent"),
        ("repeated_run", "inventory cannot repeat"),
        ("missing_config", "missing cell is outside"),
        ("pending_config", "pending attempt is outside"),
    ],
)
async def test_manifest_requires_exact_plan_and_nonduplicated_inventory(
    tmp_path: Path,
    fault: str,
    reason: str,
) -> None:
    _plan, _source, _owner, initial, _parent, pending = await checkpoint_installed(tmp_path)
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
        value["in_flight"] = pending.model_dump(mode="json")
        value["in_flight"]["reservation"]["config_id"] = "unplanned"
    with pytest.raises(ValidationError, match=reason):
        BenchmarkManifest.model_validate(value)


@pytest.mark.parametrize("field", ["run_id", "trace_id"])
async def test_pending_execution_cannot_switch_reserved_identity(
    tmp_path: Path, field: str
) -> None:
    _plan, _source, _owner, _initial, _parent, pending = await checkpoint_installed(tmp_path)
    observed = execution(make_request(), ()).model_dump(mode="json")
    observed[field] = "foreign"
    value = pending.model_dump(mode="json")
    value["execution"] = observed
    with pytest.raises(ValidationError, match="execution differs from original reserved"):
        PendingBenchmarkAttempt.model_validate(value)


async def test_manifest_reader_does_not_upgrade_or_repair_claims(tmp_path: Path) -> None:
    _plan, _source, _owner, initial, _parent, _pending = await checkpoint_installed(tmp_path)
    assert load_benchmark_manifest(initial.manifest.model_dump_json()) == initial.manifest
    changed = initial.manifest.model_dump_json().replace('"5.0.0"', '"5.0.1"', 1)
    with pytest.raises(EnvelopeError):
        load_benchmark_manifest(changed)
    with pytest.raises(TypeError, match="object"):
        load_benchmark_manifest("null")
