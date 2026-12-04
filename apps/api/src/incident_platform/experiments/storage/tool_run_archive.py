"""Read model tool runs and check the original source records."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.tool_run_plan import (
    TOOL_RUN_MANIFEST,
    CommonExportManifest,
    SourceToolRunPlan,
    load_common_manifest,
)
from incident_platform.experiments.runs.attempt_schedule import (
    AttemptCell,
    AttemptObservation,
    matrix_is_finished,
)
from incident_platform.experiments.runs.run_tool_cases import (
    CommonAttemptEnvironment,
    CommonAttemptResult,
    common_source,
)
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _add,
    _entry_mode,
    _require_empty_target,
)
from incident_platform.experiments.storage.check_saved_tool_runs import verify_common_attempt
from incident_platform.experiments.storage.final_records import FINAL_RESULT_NAME
from incident_platform.experiments.storage.output_run_records import (
    load_source_tool_record_json,
    load_source_tool_settings_json,
)
from incident_platform.experiments.storage.publish_files import (
    list_archive_files,
    publish_inspected_files,
    save_checked_final_result,
)
from incident_platform.experiments.storage.recover_tool_runs import (
    SAVED_RUN_PROGRESS,
    CommonRecoveryRecord,
)
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import (
    STATE_SAVE_UNCONFIRMED,
    ArtifactEntry,
    MissingRun,
)
from incident_platform.experiments.storage.tool_run_records import load_common_execution_record
from incident_platform.experiments.storage.tool_run_usage import total_common_usage
from incident_platform.tracing.loader import load_source_tool_trace_json

_FINAL_KIND = "model-tool-run"

@dataclass(frozen=True)
class VerifiedCommonExport:
    manifest: CommonExportManifest
    attempts: tuple[CommonAttemptResult, ...]
    output_reviews_during_check: int
    content: dict[str, bytes]


def input_path(run_id: str, key: str) -> str:
    return f"runs/{run_id}/inputs/{hash_bytes(key.encode())}.json"


def _recovery(attempt: CommonAttemptResult) -> CommonRecoveryRecord:
    return CommonRecoveryRecord(schema_id=SAVED_RUN_PROGRESS,
        run_id=attempt.record.run_id, incident_id=attempt.record.incident_id,
        stored_evidence=tuple(dump_evidence(e) for e in attempt.stored_evidence), initial_saved_state_id=attempt.initial_saved_state_id,
        state_receipt_ids=attempt.state_receipt_ids, observation_receipt_ids=attempt.observation_receipt_ids,
        unconfirmed_source_read_id=attempt.unconfirmed_source_read_id, unconfirmed_state_change_id=attempt.unconfirmed_state_change_id,
        input_keys=tuple(attempt.inputs), source_material=attempt.source_material)


def _load_recovery(raw: bytes) -> CommonRecoveryRecord:
    value = strict_json_loads(raw)
    if not isinstance(value, Mapping):
        raise TypeError("expected recovery record object")
    return CommonRecoveryRecord.model_validate(value)


def _missing(plan: SourceToolRunPlan, attempts: tuple[CommonAttemptResult, ...]) -> tuple[MissingRun, ...]:
    executed = {a.record.config_id for a in attempts}
    return tuple(MissingRun(config_id=c.config_id, reason="not-executed") for c in plan.configs if c.config_id not in executed)


def check_attempts(plan: SourceToolRunPlan, attempts: tuple[CommonAttemptResult, ...], reservation: ReservedAttempt | None) -> None:
    configs = {c.config_id: c for c in plan.configs}
    run_ids: set[str] = set()
    traces: set[str] = set()
    chains: dict[str, list[CommonAttemptResult]] = {}
    for attempt in attempts:
        run = attempt.record
        if run.config_id not in configs or run.run_id.casefold() in run_ids:
            raise ExportIntegrityError("unknown config or duplicate original attempt")
        run_ids.add(run.run_id.casefold())
        current = {attempt.action_trace.trace_id, attempt.ingestion_trace.trace_id}
        if len(current) != 2 or current & traces:
            raise ExportIntegrityError("trace identity reused across original attempts")
        traces.update(current)
        chain = chains.setdefault(run.config_id, [])
        retry = configs[run.config_id].common_factors.inference.retry
        if chain:
            if (run.retry_of_run_id != chain[-1].record.run_id or len(chain) >= retry.max_attempts
                or chain[-1].record.failure_class not in retry.retry_on
                or chain[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED):
                raise ExportIntegrityError("The retry conflicts with the saved run records or the original result is unknown.")
        elif run.retry_of_run_id is not None:
            raise ExportIntegrityError("first attempt has an unavailable retry parent")
        chain.append(attempt)
    if reservation is not None:
        if reservation.config_id not in configs or reservation.run_id.casefold() in run_ids or reservation.trace_id in traces:
            raise ExportIntegrityError("The reservation reuses an ID or differs from the plan.")
        if any(getattr(reservation.usage, name).value is not None for name in (
            "agent_calls", "llm_calls", "tool_calls", "retrieval_calls", "input_tokens", "output_tokens", "provider_latency_ms"
        )) or reservation.usage.provider_cost.amount is not None:
            raise ExportIntegrityError("uncertain reservation usage must remain unavailable")
        chain = chains.get(reservation.config_id, [])
        retry = configs[reservation.config_id].common_factors.inference.retry
        if reservation.retry_of_run_id != (chain[-1].record.run_id if chain else None) or (chain and (
            len(chain) >= retry.max_attempts or chain[-1].record.failure_class not in retry.retry_on
            or chain[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED)):
            raise ExportIntegrityError("The retry does not follow the saved attempts or allowed limit.")


def _read(content: dict[str, bytes], path: str) -> bytes:
    try:
        return content[path]
    except KeyError as error:
        raise ExportIntegrityError("required common artifact is unavailable") from error


def _is_final(
    plan: SourceToolRunPlan, attempts: tuple[CommonAttemptResult, ...],
    reservation: ReservedAttempt | None,
) -> bool:
    if reservation is not None or any(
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


async def verify_common_export(directory: Path, *, environment: CommonAttemptEnvironment,
                               expected_plan: SourceToolRunPlan | None = None) -> VerifiedCommonExport:
    paths = list_archive_files(directory, expected_kind=_FINAL_KIND, expected_entry=MANIFEST_PATH)
    content = {path: (directory / path).read_bytes() for path in paths}
    manifest = load_common_manifest(_read(content, MANIFEST_PATH))
    plan = manifest.plan
    if expected_plan is not None and typed_bytes(plan) != typed_bytes(expected_plan):
        raise ExportIntegrityError("manifest differs from independently installed saved plan")
    inventory = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if set(inventory) != paths - {MANIFEST_PATH} or len({p.casefold() for p in paths}) != len(paths):
        raise ExportIntegrityError("archive has unknown/missing/case-colliding entries")
    if any(hash_bytes(content[p]) != digest for p, digest in inventory.items()):
        raise ExportIntegrityError("archive differs from exact saved byte inventory")
    if manifest.result_refs:
        raise ExportIntegrityError("This export contains run records. Save scoring files separately.")
    required = {MANIFEST_PATH}
    configs = {c.config_id: c for c in plan.configs}
    if manifest.config_refs != tuple(f"configs/{c.config_id}.json" for c in plan.configs):
        raise ExportIntegrityError("configuration inventory differs from complete planned matrix")
    sources = {}
    for config, path in zip(plan.configs, manifest.config_refs, strict=True):
        required.add(path)
        if typed_bytes(load_source_tool_settings_json(_read(content, path))) != typed_bytes(config):
            raise ExportIntegrityError("saved config differs from full effective saved values")
        source = common_source(config, environment)
        source_path = f"sources/{config.config_id}.json"
        required.add(source_path)
        if _read(content, source_path) != typed_bytes(source):
            raise ExportIntegrityError("saved scenario differs from independently installed source")
        sources[config.config_id] = source
    attempts = []
    for path in manifest.runs:
        required.add(path)
        run = load_source_tool_record_json(_read(content, path))
        prefix = f"runs/{run.run_id}"
        if path != f"{prefix}/run-record.json" or run.config_id not in configs:
            raise ExportIntegrityError("run path or scope differs from manifest")
        companions = tuple(f"{prefix}/{name}.json" for name in ("execution", "trace", "ingestion-trace", "recovery"))
        required.update(companions)
        execution = load_common_execution_record(_read(content, companions[0]))
        recovery = _load_recovery(_read(content, companions[3]))
        if (recovery.run_id, recovery.incident_id) != (run.run_id, run.incident_id):
            raise ExportIntegrityError("The recovery record IDs point to another attempt.")
        inputs = {}
        for key in recovery.input_keys:
            stored_path = input_path(run.run_id, key)
            required.add(stored_path)
            inputs[key] = _read(content, stored_path)
        last = execution.calls[-1] if execution.calls else None
        if run.artifact_refs.trace != companions[1]:
            raise ExportIntegrityError("run trace reference differs from its companion")
        raw_path = f"{prefix}/raw-output.txt" if last and last.completion_text is not None else None
        output_path = f"{prefix}/output.json" if execution.acceptance and execution.acceptance.result.output else None
        if (run.artifact_refs.raw_output, run.artifact_refs.validated_output) != (raw_path, output_path):
            raise ExportIntegrityError("output references differ from actual saved observations")
        if raw_path is not None:
            required.add(raw_path)
            assert last is not None and last.completion_text is not None
            if _read(content, raw_path) != last.completion_text.encode():
                raise ExportIntegrityError("original model payload bytes changed")
        if output_path is not None:
            required.add(output_path)
            assert execution.acceptance is not None and execution.acceptance.result.output is not None
            if _read(content, output_path) != typed_bytes(execution.acceptance.result.output):
                raise ExportIntegrityError("accepted output bytes changed")
        attempts.append(CommonAttemptResult(run, execution, sources[run.config_id],
            load_source_tool_trace_json(_read(content, companions[1])), load_source_tool_trace_json(_read(content, companions[2])),
            tuple(parse_evidence(e) for e in recovery.stored_evidence), inputs, recovery.initial_saved_state_id, recovery.state_receipt_ids,
            recovery.observation_receipt_ids, recovery.unconfirmed_source_read_id, recovery.unconfirmed_state_change_id, recovery.source_material))
    checked_attempts = tuple(attempts)
    if (directory / FINAL_RESULT_NAME).exists() and not _is_final(plan, checked_attempts, manifest.in_flight):
        raise ExportIntegrityError("a final result requires every case to finish")
    if required != paths or manifest.missing_or_unexecuted != _missing(plan, checked_attempts):
        raise ExportIntegrityError("Unexpected files or a wrong count of planned cases without results.")
    check_attempts(plan, checked_attempts, manifest.in_flight)
    usage = tuple(a.record.usage for a in checked_attempts) + ((manifest.in_flight.usage,) if manifest.in_flight else ())
    if typed_bytes(total_common_usage(usage)) != typed_bytes(manifest.total_attempt_usage):
        raise ExportIntegrityError("total original usage differs from all saved attempts/reservations")
    output_reviews = 0
    for attempt in checked_attempts:
        output_reviews += await verify_common_attempt(configs[attempt.record.config_id], attempt, environment)
    return VerifiedCommonExport(manifest, checked_attempts, output_reviews, content)


async def write_common_export(directory: Path, *, plan: SourceToolRunPlan, attempts: tuple[CommonAttemptResult, ...],
    environment: CommonAttemptEnvironment, export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: ReservedAttempt | None = None,
    mark_final: bool = False,
) -> VerifiedCommonExport:
    if directory.exists() or directory.is_symlink():
        _entry_mode(directory)
    _require_empty_target(directory)
    checked = SourceToolRunPlan.model_validate(plan)
    check_attempts(checked, attempts, in_flight)
    files: dict[str, bytes] = {}
    configs = []
    for config in checked.configs:
        path = f"configs/{config.config_id}.json"
        configs.append(path)
        _add(files, path, typed_bytes(config), load_source_tool_settings_json)
        _add(files, f"sources/{config.config_id}.json", typed_bytes(common_source(config, environment)), None)
    runs = []
    for attempt in attempts:
        run = attempt.record
        prefix = f"runs/{run.run_id}"
        path = f"{prefix}/run-record.json"
        runs.append(path)
        _add(files, path, typed_bytes(run), load_source_tool_record_json)
        _add(files, f"{prefix}/execution.json", typed_bytes(attempt.execution), load_common_execution_record)
        _add(files, f"{prefix}/trace.json", typed_bytes(attempt.action_trace), load_source_tool_trace_json)
        _add(files, f"{prefix}/ingestion-trace.json", typed_bytes(attempt.ingestion_trace), load_source_tool_trace_json)
        _add(files, f"{prefix}/recovery.json", typed_bytes(_recovery(attempt)), _load_recovery)
        for key, value in attempt.inputs.items():
            _add(files, input_path(run.run_id, key), bytes(value), None)
        last = attempt.execution.calls[-1] if attempt.execution.calls else None
        if run.artifact_refs.raw_output is not None:
            assert last is not None and last.completion_text is not None
            _add(files, run.artifact_refs.raw_output, last.completion_text.encode(), None)
        if run.artifact_refs.validated_output is not None:
            assert attempt.execution.acceptance is not None and attempt.execution.acceptance.result.output is not None
            _add(files, run.artifact_refs.validated_output, typed_bytes(attempt.execution.acceptance.result.output), None)
    usage = tuple(a.record.usage for a in attempts) + ((in_flight.usage,) if in_flight else ())
    first = checked.configs[0]
    manifest = CommonExportManifest(schema_id=TOOL_RUN_MANIFEST, export_id=export_id,
        suite_id=first.suite_id, batch_id=first.batch_id, batch_kind="workflow_check", created_at=created_at,
        plan=checked, checkpoint_sequence=checkpoint_sequence, parent_manifest_sha256=parent_manifest_sha256,
        in_flight=in_flight, planned_run_count=len(checked.configs), config_refs=tuple(configs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=path, sha256=hash_bytes(raw)) for path, raw in files.items()),
        result_refs=(), missing_or_unexecuted=_missing(checked, attempts), total_attempt_usage=total_common_usage(usage))
    files[MANIFEST_PATH] = typed_bytes(manifest)

    async def inspect(path: Path) -> VerifiedCommonExport:
        return await verify_common_export(path, environment=environment, expected_plan=checked)

    if mark_final and _is_final(checked, attempts, in_flight):
        return await save_checked_final_result(
            directory, files, inspect, kind=_FINAL_KIND, entry=MANIFEST_PATH,
        )
    return await publish_inspected_files(directory, files, inspect)
