"""Check the files in a model benchmark against the selected plan."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.benchmark_plan import (
    MODEL_TEST_MANIFEST,
    BenchmarkManifest,
    BenchmarkPlan,
    UnfinishedBenchmarkAttempt,
    load_benchmark_manifest,
)
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkRunSettings,
    load_model_benchmark_settings_json,
)
from incident_platform.experiments.runs.attempt_schedule import (
    AttemptCell,
    AttemptObservation,
    matrix_is_finished,
)
from incident_platform.experiments.runs.finish_case import RunFinishRecord
from incident_platform.experiments.runs.verified_tool_run import load_benchmark_execution
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _add,
    _require_empty_target,
)
from incident_platform.experiments.storage.benchmark_records import load_model_benchmark_record_json
from incident_platform.experiments.storage.benchmark_results import (
    BenchmarkAttempt,
    check_attempt_join,
)
from incident_platform.experiments.storage.benchmark_state_history import ActiveBenchmarkHistory
from incident_platform.experiments.storage.check_benchmark_history import (
    check_benchmark_observations,
)
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.publish_files import (
    list_archive_files,
    publish_inspected_files,
    save_checked_final_result,
)
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import (
    SAVED_RUN_STRUCTURE,
    STATE_SAVE_UNCONFIRMED,
    ArtifactEntry,
    MissingRun,
)
from incident_platform.experiments.storage.tool_run_archive import _load_recovery, input_path
from incident_platform.experiments.storage.tool_run_usage import total_common_usage
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.state.binding import parse_state_binding
from incident_platform.state.delta import load_state_delta_json
from incident_platform.tracing.loader import load_model_benchmark_trace_json

SourceLoader = Callable[[ModelBenchmarkRunSettings], ScenarioDefinition]


_FINAL_KIND = "model-benchmark"
_SAVED_STATE_FILE = "saved_state.json"


@dataclass(frozen=True)
class InspectedBenchmark:
    manifest: BenchmarkManifest
    attempts: tuple[BenchmarkAttempt, ...]
    content: dict[str, bytes]


def _missing(plan: BenchmarkPlan, attempts: tuple[BenchmarkAttempt, ...]) -> tuple[MissingRun, ...]:
    done = {attempt.record.config_id for attempt in attempts}
    return tuple(MissingRun(config_id=config.config_id, reason="not-executed") for config in plan.configs if config.config_id not in done)


def check_inventory(plan: BenchmarkPlan, attempts: tuple[BenchmarkAttempt, ...], unfinished_attempt: UnfinishedBenchmarkAttempt | None) -> None:
    configs = {config.config_id: config for config in plan.configs}
    runs: set[str] = set()
    traces: set[str] = set()
    chains: dict[str, list[BenchmarkAttempt]] = {}
    for attempt in attempts:
        run = attempt.record
        if run.config_id not in configs or run.run_id.casefold() in runs:
            raise ExportIntegrityError("unknown configuration or duplicated original run")
        runs.add(run.run_id.casefold())
        check_attempt_join(attempt, configs[run.config_id])
        check_benchmark_observations(configs[run.config_id], attempt)
        selected = {attempt.action_trace.trace_id, attempt.ingestion_trace.trace_id}
        if len(selected) != 2 or selected & traces:
            raise ExportIntegrityError("original trace identities cannot repeat")
        traces.update(selected)
        chain = chains.setdefault(run.config_id, [])
        retry = configs[run.config_id].common_factors.inference.retry
        if run.retry_of_run_id != (chain[-1].record.run_id if chain else None) or (chain and (
            len(chain) >= retry.max_attempts or chain[-1].record.failure_class not in retry.retry_on
            or chain[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED
        )):
            raise ExportIntegrityError("The retry differs from the planned limits or the original result is unconfirmed.")
        chain.append(attempt)
    if unfinished_attempt is not None:
        value = unfinished_attempt.reservation
        if value.config_id not in configs or value.run_id.casefold() in runs or value.trace_id in traces:
            raise ExportIntegrityError("The unfinished attempt reuses an ID or differs from the saved plan.")
        chain = chains.get(value.config_id, [])
        retry = configs[value.config_id].common_factors.inference.retry
        if value.retry_of_run_id != (chain[-1].record.run_id if chain else None) or (chain and (
            len(chain) >= retry.max_attempts or chain[-1].record.failure_class not in retry.retry_on
            or chain[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED
        )):
            raise ExportIntegrityError("The unfinished retry does not match the earlier attempts.")


def _read(files: dict[str, bytes], path: str) -> bytes:
    try:
        return files[path]
    except KeyError as error:
        raise ExportIntegrityError("required original artifact unavailable") from error


def _is_final(
    plan: BenchmarkPlan, attempts: tuple[BenchmarkAttempt, ...],
    unfinished_attempt: UnfinishedBenchmarkAttempt | None,
) -> bool:
    if unfinished_attempt is not None or any(
        attempt.record.state_commit_status == STATE_SAVE_UNCONFIRMED for attempt in attempts
    ):
        return False
    return matrix_is_finished(
        tuple(AttemptCell(config.config_id, config.common_factors.inference.retry)
              for config in plan.configs),
        tuple(AttemptObservation(
            attempt.record.config_id, attempt.record.run_id, attempt.record.failure_class,
        ) for attempt in attempts),
    )


async def inspect_benchmark(directory: Path, *, source: SourceLoader,
                            expected_plan: BenchmarkPlan | None = None) -> InspectedBenchmark:
    paths = list_archive_files(directory, expected_kind=_FINAL_KIND, expected_entry=MANIFEST_PATH)
    files = {path: (directory / path).read_bytes() for path in paths}
    manifest = load_benchmark_manifest(_read(files, MANIFEST_PATH))
    plan = manifest.plan
    if expected_plan is not None and typed_bytes(plan) != typed_bytes(expected_plan):
        raise ExportIntegrityError("imported plan differs from installed saved values")
    index = {item.path: item.sha256 for item in manifest.artifact_index}
    if (set(index) != paths - {MANIFEST_PATH} or len({path.casefold() for path in paths}) != len(paths)
        or any(hash_bytes(files[path]) != digest for path, digest in index.items())):
        raise ExportIntegrityError("original byte inventory changed or contains unknown/colliding paths")
    if manifest.result_refs:
        raise ExportIntegrityError("structural producer does not fabricate scoring artifacts")
    configs = {config.config_id: config for config in plan.configs}
    if manifest.config_refs != tuple(f"configs/{config.config_id}.json" for config in plan.configs):
        raise ExportIntegrityError("configuration inventory differs from saved plan")
    required = {MANIFEST_PATH}
    sources = {}
    for config, path in zip(plan.configs, manifest.config_refs, strict=True):
        required.add(path)
        if typed_bytes(load_model_benchmark_settings_json(_read(files, path))) != typed_bytes(config):
            raise ExportIntegrityError("effective configuration bytes differ")
        scenario = source(config)
        source_path = f"sources/{config.config_id}.json"
        required.add(source_path)
        if typed_bytes(scenario) != _read(files, source_path):
            raise ExportIntegrityError("original scenario differs from independently selected source")
        sources[config.config_id] = scenario
    attempts = []
    for path in manifest.runs:
        required.add(path)
        run = load_model_benchmark_record_json(_read(files, path))
        prefix = f"runs/{run.run_id}"
        if path != f"{prefix}/run-record.json" or run.config_id not in configs:
            raise ExportIntegrityError("run path/scope differs from original plan")
        companions = tuple(f"{prefix}/{name}.json" for name in ("execution", "trace", "ingestion-trace", "recovery"))
        required.update(companions)
        execution = load_benchmark_execution(_read(files, companions[0]))
        recovery = _load_recovery(_read(files, companions[3]))
        inputs = {}
        for key in recovery.input_keys:
            artifact = input_path(run.run_id, key)
            required.add(artifact)
            inputs[key] = _read(files, artifact)
        actions = []
        for index_, action_path in enumerate(run.finish_attempts):
            if action_path != f"{prefix}/finish_attempt_{index_:04d}.json":
                raise ExportIntegrityError("final action inventory differs from original order")
            required.add(action_path)
            actions.append(RunFinishRecord.model_validate(strict_json_loads(_read(files, action_path))))
        planning = next((call for call in execution.calls if call.call_id == execution.planning_call_id), None)
        raw = f"{prefix}/raw-output.txt" if planning and planning.completion_text is not None else None
        output = execution.acceptance.result.output if execution.acceptance else None
        output_path = f"{prefix}/output.json" if output is not None else None
        if (run.artifact_refs.trace, run.artifact_refs.raw_output, run.artifact_refs.validated_output) != (companions[1], raw, output_path):
            raise ExportIntegrityError("run artifact refs differ from original planner/output observations")
        if raw is not None:
            required.add(raw)
            assert planning is not None and planning.completion_text is not None
            if _read(files, raw) != planning.completion_text.encode():
                raise ExportIntegrityError("original planner payload bytes changed")
        if output_path is not None:
            required.add(output_path)
            assert output is not None
            if _read(files, output_path) != typed_bytes(output):
                raise ExportIntegrityError("original observed output bytes changed")
        active = None
        state_prefix = f"{prefix}/state/"
        state_paths = {path for path in paths if path.startswith(state_prefix)}
        if state_paths:
            delta_paths = sorted(path for path in state_paths if path.startswith(state_prefix + "deltas/"))
            saved_state_path = state_prefix + _SAVED_STATE_FILE
            expected_paths = {
                saved_state_path,
                state_prefix + "target.json",
                *(state_prefix + f"deltas/{index:06d}.json" for index in range(len(delta_paths))),
            }
            if state_paths != expected_paths:
                raise ExportIntegrityError("native active history inventory is incomplete")
            required.update(state_paths)
            active = ActiveBenchmarkHistory(saved_state_bytes=_read(files, saved_state_path),
                deltas=tuple(load_state_delta_json(_read(files, path)) for path in delta_paths),
                target=parse_state_binding(strict_json_loads(_read(files, state_prefix + "target.json"))))
        attempts.append(BenchmarkAttempt(run, execution, sources[run.config_id],
            load_model_benchmark_trace_json(_read(files, companions[1])), load_model_benchmark_trace_json(_read(files, companions[2])),
            recovery, inputs, tuple(actions), active))
    checked_attempts = tuple(attempts)
    check_inventory(plan, checked_attempts, manifest.in_flight)
    if (directory / FINAL_RESULT_NAME).exists() and not _is_final(plan, checked_attempts, manifest.in_flight):
        raise ExportIntegrityError("a final result requires every case to finish")
    if required != paths or manifest.missing_or_unexecuted != _missing(plan, checked_attempts):
        raise ExportIntegrityError("Unexpected files or a changed list of planned cases without results.")
    usage = tuple(attempt.record.usage for attempt in checked_attempts) + ((manifest.in_flight.reservation.usage,) if manifest.in_flight else ())
    if typed_bytes(total_common_usage(usage)) != typed_bytes(manifest.total_attempt_usage):
        raise ExportIntegrityError("total attempt/reservation usage differs")
    return InspectedBenchmark(manifest, checked_attempts, files)


async def write_benchmark(directory: Path, *, plan: BenchmarkPlan, attempts: tuple[BenchmarkAttempt, ...],
    source: SourceLoader, export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: UnfinishedBenchmarkAttempt | None = None,
    mark_final: bool = False,
) -> InspectedBenchmark:
    _require_empty_target(directory)
    checked = BenchmarkPlan.model_validate(plan)
    check_inventory(checked, attempts, in_flight)
    files: dict[str, bytes] = {}
    configs = []
    for config in checked.configs:
        path = f"configs/{config.config_id}.json"
        configs.append(path)
        _add(files, path, typed_bytes(config), load_model_benchmark_settings_json)
        _add(files, f"sources/{config.config_id}.json", typed_bytes(source(config)), None)
    runs = []
    for attempt in attempts:
        prefix = f"runs/{attempt.record.run_id}"
        path = f"{prefix}/run-record.json"
        runs.append(path)
        for path_, value in ((path, attempt.record), (f"{prefix}/execution.json", attempt.execution),
            (f"{prefix}/trace.json", attempt.action_trace), (f"{prefix}/ingestion-trace.json", attempt.ingestion_trace),
            (f"{prefix}/recovery.json", attempt.recovery)):
            _add(files, path_, typed_bytes(value), None)
        if attempt.active_history is not None:
            active = attempt.active_history
            _add(files, f"{prefix}/state/{_SAVED_STATE_FILE}", active.saved_state_bytes, None)
            _add(files, f"{prefix}/state/target.json", typed_bytes(active.target), None)
            for index, delta in enumerate(active.deltas):
                _add(files, f"{prefix}/state/deltas/{index:06d}.json", typed_bytes(delta), None)
        for key, raw_input in attempt.inputs.items():
            _add(files, input_path(attempt.record.run_id, key), bytes(raw_input), None)
        if attempt.record.finish_attempts != tuple(f"{prefix}/finish_attempt_{i:04d}.json" for i in range(len(attempt.finish_attempts))):
            raise ExportIntegrityError("complete final action inventory required")
        for path_, action in zip(attempt.record.finish_attempts, attempt.finish_attempts, strict=True):
            _add(files, path_, typed_bytes(action), None)
        planning = next((call for call in attempt.execution.calls if call.call_id == attempt.execution.planning_call_id), None)
        if attempt.record.artifact_refs.raw_output is not None:
            if planning is None or planning.completion_text is None:
                raise ExportIntegrityError("original planner payload unavailable")
            _add(files, attempt.record.artifact_refs.raw_output, planning.completion_text.encode(), None)
        if attempt.record.artifact_refs.validated_output is not None:
            if attempt.execution.acceptance is None or attempt.execution.acceptance.result.output is None:
                raise ExportIntegrityError("original observed output unavailable")
            _add(files, attempt.record.artifact_refs.validated_output, typed_bytes(attempt.execution.acceptance.result.output), None)
    usage = tuple(attempt.record.usage for attempt in attempts) + ((in_flight.reservation.usage,) if in_flight else ())
    first = checked.configs[0]
    manifest = BenchmarkManifest(schema_id=MODEL_TEST_MANIFEST, export_id=export_id,
        suite_id=first.suite_id, batch_id=first.batch_id, batch_kind="workflow_check", created_at=created_at,
        plan=checked, checkpoint_sequence=checkpoint_sequence, parent_manifest_sha256=parent_manifest_sha256,
        in_flight=in_flight, planned_run_count=len(checked.configs), config_refs=tuple(configs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=path, sha256=hash_bytes(raw)) for path, raw in files.items()),
        result_refs=(), missing_or_unexecuted=_missing(checked, attempts), total_attempt_usage=total_common_usage(usage),
        inspection=SAVED_RUN_STRUCTURE)
    files[MANIFEST_PATH] = typed_bytes(manifest)

    async def inspect(path: Path) -> InspectedBenchmark:
        return await inspect_benchmark(path, source=source, expected_plan=checked)

    if mark_final and _is_final(checked, attempts, in_flight):
        return await save_checked_final_result(
            directory, files, inspect, kind=_FINAL_KIND, entry=MANIFEST_PATH,
        )
    return await publish_inspected_files(directory, files, inspect)
