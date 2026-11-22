"""Exact B3 archives: historical reconciliation, never portable source authority."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from incident_platform.experiments.archive_publication import publish_inspected_files
from incident_platform.experiments.export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _add,
    _entry_mode,
    _export_files,
    _json_bytes,
    _require_empty_target,
)
from incident_platform.experiments.fixed_role_config import load_experiment_config_v4_json
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import ArtifactEntry, MissingRun
from incident_platform.experiments.role_records import (
    ExportManifestV3,
    RoleExecutionPlan,
    RoleExecutionRecord,
    RunRecordV4,
    load_role_record,
)
from incident_platform.experiments.role_replay import replay_completed_roles, typed_bytes
from incident_platform.experiments.role_runner import (
    RoleAttemptEnvironment,
    RoleAttemptResult,
    role_source,
)
from incident_platform.tracing.loader import load_trace_record_v4_json


@dataclass(frozen=True)
class VerifiedRoleExport:
    manifest: ExportManifestV3
    attempts: tuple[RoleAttemptResult, ...]
    offline_replayed_calls: int
    content: dict[str, bytes]


def _missing(plan: RoleExecutionPlan, attempts: tuple[RoleAttemptResult, ...]) -> tuple[MissingRun, ...]:
    executed = {a.record.config_id for a in attempts}
    return tuple(MissingRun(config_id=c.config_id, reason="not-executed") for c in plan.configs
                 if c.config_id not in executed)


def _check_attempts(plan: RoleExecutionPlan, attempts: tuple[RoleAttemptResult, ...],
                    pending: ReservedAttempt | None) -> None:
    configs = {c.config_id: c for c in plan.configs}
    seen: set[str] = set()
    traces: set[str] = set()
    prior: dict[str, list[RunRecordV4]] = {}
    for attempt in attempts:
        run = attempt.record
        if run.config_id not in configs or run.run_id.casefold() in seen:
            raise ExportIntegrityError("unknown configuration or duplicate attempt")
        seen.add(run.run_id.casefold())
        identities = {attempt.action_trace.trace_id, attempt.ingestion_trace.trace_id}
        if len(identities) != 2 or traces & identities:
            raise ExportIntegrityError("trace identity reused across stages/attempts")
        traces.update(identities)
        parents = prior.setdefault(run.config_id, [])
        retry = configs[run.config_id].common_factors.inference.retry
        if parents:
            if (run.retry_of_run_id != parents[-1].run_id or len(parents) >= retry.max_attempts
                or parents[-1].failure_class not in retry.retry_on):
                raise ExportIntegrityError("attempt violates frozen retry chain")
        elif run.retry_of_run_id is not None:
            raise ExportIntegrityError("first attempt has no retained retry parent")
        parents.append(run)
    if pending is not None:
        if any(getattr(pending.usage, field).value is not None for field in (
            "agent_calls", "llm_calls", "tool_calls", "retrieval_calls", "input_tokens",
            "output_tokens", "provider_latency_ms",
        )) or pending.usage.provider_cost.amount is not None:
            raise ExportIntegrityError("uncommitted reservation usage must remain unavailable")
        if pending.config_id not in configs or pending.run_id.casefold() in seen or pending.trace_id in traces:
            raise ExportIntegrityError("pending reservation collides with retained scope")
        parents = prior.get(pending.config_id, [])
        retry = configs[pending.config_id].common_factors.inference.retry
        if pending.retry_of_run_id != (parents[-1].run_id if parents else None):
            raise ExportIntegrityError("pending retry parent differs")
        if parents and (len(parents) >= retry.max_attempts or parents[-1].failure_class not in retry.retry_on):
            raise ExportIntegrityError("pending retry exceeds bounds")


def _read(content: dict[str, bytes], path: str) -> bytes:
    try:
        return content[path]
    except KeyError as error:
        raise ExportIntegrityError("referenced role artifact is missing") from error


async def verify_role_export(directory: Path, *, environment: RoleAttemptEnvironment,
                             expected_plan: RoleExecutionPlan | None = None) -> VerifiedRoleExport:
    paths = _export_files(directory)
    if MANIFEST_PATH not in paths:
        raise ExportIntegrityError("role manifest is missing")
    content = {p: (directory / p).read_bytes() for p in paths}
    manifest = load_role_record(content[MANIFEST_PATH], ExportManifestV3, "export_manifest", "3.0.0")
    plan = manifest.plan
    if expected_plan is not None and typed_bytes(plan) != typed_bytes(expected_plan):
        raise ExportIntegrityError("archive differs from independently installed plan")
    inventory = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if set(inventory) != paths - {MANIFEST_PATH} or len({p.casefold() for p in paths}) != len(paths):
        raise ExportIntegrityError("archive inventory differs or has case collisions")
    if any(hashlib.sha256(content[p]).hexdigest() != digest for p, digest in inventory.items()):
        raise ExportIntegrityError("archive bytes differ from inventory")
    required = {MANIFEST_PATH}
    expected_configs = tuple(f"configs/{c.config_id}.json" for c in plan.configs)
    if manifest.config_refs != expected_configs:
        raise ExportIntegrityError("configuration inventory differs from explicit plan")
    configs = {c.config_id: c for c in plan.configs}
    sources = {}
    for config, path in zip(plan.configs, manifest.config_refs, strict=True):
        required.add(path)
        loaded = load_experiment_config_v4_json(_read(content, path))
        if typed_bytes(loaded) != typed_bytes(config):
            raise ExportIntegrityError("config artifact differs from exact planned effective values")
        source = role_source(config, environment)
        source_path = f"sources/{config.config_id}.json"
        required.add(source_path)
        if content.get(source_path) != typed_bytes(source):
            raise ExportIntegrityError("scenario differs from independently installed source")
        sources[config.config_id] = source
    attempts = []
    for path in manifest.runs:
        required.add(path)
        run = load_role_record(_read(content, path), RunRecordV4, "run_record", "4.0.0")
        if path != f"runs/{run.run_id}/run-record.json" or run.config_id not in configs:
            raise ExportIntegrityError("run inventory scope differs")
        expected = (f"runs/{run.run_id}/execution.json", f"runs/{run.run_id}/trace.json",
                    f"runs/{run.run_id}/ingestion-trace.json")
        if (run.execution_ref, run.trace_ref, run.ingestion_trace_ref) != expected:
            raise ExportIntegrityError("run companion paths differ from owning run")
        required.update(expected)
        execution = load_role_record(_read(content, run.execution_ref), RoleExecutionRecord, "role_execution", "1.0.0")
        attempts.append(RoleAttemptResult(run, execution, sources[run.config_id],
            load_trace_record_v4_json(_read(content, run.trace_ref)),
            load_trace_record_v4_json(_read(content, run.ingestion_trace_ref))))
    retained = tuple(attempts)
    if required != paths or manifest.missing_or_unexecuted != _missing(plan, retained):
        raise ExportIntegrityError("unexpected artifacts or missing-cell declaration")
    _check_attempts(plan, retained, manifest.in_flight)
    replayed = 0
    for attempt in retained:
        replayed += await replay_completed_roles(configs[attempt.record.config_id], attempt, environment)
    return VerifiedRoleExport(manifest, retained, replayed, content)


async def write_role_export(directory: Path, *, plan: RoleExecutionPlan,
    attempts: tuple[RoleAttemptResult, ...], environment: RoleAttemptEnvironment,
    export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: ReservedAttempt | None = None,
) -> VerifiedRoleExport:
    if directory.exists() or directory.is_symlink():
        _entry_mode(directory)
    _require_empty_target(directory)
    _check_attempts(plan, attempts, in_flight)
    files: dict[str, bytes] = {}
    configs = []
    for config in plan.configs:
        path = f"configs/{config.config_id}.json"
        configs.append(path)
        _add(files, path, typed_bytes(config), load_experiment_config_v4_json)
        _add(files, f"sources/{config.config_id}.json", typed_bytes(role_source(config, environment)), None)
    runs = []
    for attempt in attempts:
        run = attempt.record
        path = f"runs/{run.run_id}/run-record.json"
        runs.append(path)
        _add(files, path, typed_bytes(run), lambda raw: load_role_record(raw, RunRecordV4, "run_record", "4.0.0"))
        _add(files, run.execution_ref, _json_bytes(attempt.execution.model_dump(mode="json", exclude_unset=True)), lambda raw: load_role_record(
            raw, RoleExecutionRecord, "role_execution", "1.0.0"))
        _add(files, run.trace_ref, typed_bytes(attempt.action_trace), load_trace_record_v4_json)
        _add(files, run.ingestion_trace_ref, typed_bytes(attempt.ingestion_trace), load_trace_record_v4_json)
    manifest = ExportManifestV3(schema_id="export_manifest", schema_version="3.0.0", export_id=export_id,
        created_at=created_at, plan=plan, config_refs=tuple(configs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=p, sha256=hashlib.sha256(data).hexdigest()) for p, data in files.items()),
        missing_or_unexecuted=_missing(plan, attempts), checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight, result_refs=())
    files[MANIFEST_PATH] = typed_bytes(manifest)
    return await publish_inspected_files(directory, files, lambda path: verify_role_export(
        path, environment=environment, expected_plan=plan,
    ))
