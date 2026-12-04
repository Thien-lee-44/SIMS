"""Save and read fixed-role runs using the installed source readers."""

from dataclasses import dataclass
from pathlib import Path

from incident_platform.common.content_hash import hash_bytes
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.inputs.role_settings import load_five_role_settings_json
from incident_platform.experiments.runs.role_runner import (
    RoleAttemptEnvironment,
    RoleAttemptResult,
    role_source,
)
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _add,
    _entry_mode,
    _json_bytes,
    _require_empty_target,
)
from incident_platform.experiments.storage.promote_archive import promote_completed_archive
from incident_platform.experiments.storage.publish_files import (
    list_archive_files,
    publish_inspected_files,
    save_checked_final_result,
)
from incident_platform.experiments.storage.replay_roles import replay_completed_roles, typed_bytes
from incident_platform.experiments.storage.role_records import (
    ROLE_RUN_MANIFEST,
    FiveRoleManifest,
    FiveRoleRunRecord,
    RoleExecutionPlan,
    RoleExecutionRecord,
    load_role_record,
)
from incident_platform.experiments.storage.run_records import ArtifactEntry, MissingRun
from incident_platform.tracing.loader import load_five_role_trace_json

FIXED_RESULT_KIND = "fixed-role-batch"


@dataclass(frozen=True)
class VerifiedRoleExport:
    manifest: FiveRoleManifest
    attempts: tuple[RoleAttemptResult, ...]
    recorded_calls_checked: int
    content: dict[str, bytes]


def _missing(plan: RoleExecutionPlan, attempts: tuple[RoleAttemptResult, ...]) -> tuple[MissingRun, ...]:
    executed = {a.record.config_id for a in attempts}
    return tuple(MissingRun(config_id=c.config_id, reason="not-executed") for c in plan.configs
                 if c.config_id not in executed)


def _check_attempts(plan: RoleExecutionPlan, attempts: tuple[RoleAttemptResult, ...],
                    reservation: ReservedAttempt | None) -> None:
    configs = {c.config_id: c for c in plan.configs}
    seen: set[str] = set()
    traces: set[str] = set()
    prior: dict[str, list[FiveRoleRunRecord]] = {}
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
                raise ExportIntegrityError("attempt violates saved retry chain")
        elif run.retry_of_run_id is not None:
            raise ExportIntegrityError("first attempt has no saved retry parent")
        parents.append(run)
    if reservation is not None:
        if any(getattr(reservation.usage, field).value is not None for field in (
            "agent_calls", "llm_calls", "tool_calls", "retrieval_calls", "input_tokens",
            "output_tokens", "provider_latency_ms",
        )) or reservation.usage.provider_cost.amount is not None:
            raise ExportIntegrityError("uncommitted reservation usage must remain unavailable")
        if reservation.config_id not in configs or reservation.run_id.casefold() in seen or reservation.trace_id in traces:
            raise ExportIntegrityError("The reservation does not match the plan or reuses a saved run or trace ID.")
        parents = prior.get(reservation.config_id, [])
        retry = configs[reservation.config_id].common_factors.inference.retry
        if reservation.retry_of_run_id != (parents[-1].run_id if parents else None):
            raise ExportIntegrityError("The retry names a different earlier attempt.")
        if parents and (len(parents) >= retry.max_attempts or parents[-1].failure_class not in retry.retry_on):
            raise ExportIntegrityError("The retry exceeds the allowed number of attempts.")


def _read(content: dict[str, bytes], path: str) -> bytes:
    try:
        return content[path]
    except KeyError as error:
        raise ExportIntegrityError("referenced role artifact is missing") from error


async def verify_role_export(directory: Path, *, environment: RoleAttemptEnvironment,
                             expected_plan: RoleExecutionPlan | None = None) -> VerifiedRoleExport:
    paths = list_archive_files(directory, expected_kind=FIXED_RESULT_KIND, expected_entry=MANIFEST_PATH)
    if MANIFEST_PATH not in paths:
        raise ExportIntegrityError("role manifest is missing")
    content = {p: (directory / p).read_bytes() for p in paths}
    manifest = load_role_record(content[MANIFEST_PATH], FiveRoleManifest)
    plan = manifest.plan
    if expected_plan is not None and typed_bytes(plan) != typed_bytes(expected_plan):
        raise ExportIntegrityError("archive differs from independently installed plan")
    inventory = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if set(inventory) != paths - {MANIFEST_PATH} or len({p.casefold() for p in paths}) != len(paths):
        raise ExportIntegrityError("archive inventory differs or has case collisions")
    if any(hash_bytes(content[p]) != digest for p, digest in inventory.items()):
        raise ExportIntegrityError("archive bytes differ from inventory")
    required = {MANIFEST_PATH}
    expected_configs = tuple(f"configs/{c.config_id}.json" for c in plan.configs)
    if manifest.config_refs != expected_configs:
        raise ExportIntegrityError("configuration inventory differs from explicit plan")
    configs = {c.config_id: c for c in plan.configs}
    sources = {}
    for config, path in zip(plan.configs, manifest.config_refs, strict=True):
        required.add(path)
        loaded = load_five_role_settings_json(_read(content, path))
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
        run = load_role_record(_read(content, path), FiveRoleRunRecord)
        if path != f"runs/{run.run_id}/run-record.json" or run.config_id not in configs:
            raise ExportIntegrityError("run inventory scope differs")
        expected = (f"runs/{run.run_id}/execution.json", f"runs/{run.run_id}/trace.json",
                    f"runs/{run.run_id}/ingestion-trace.json")
        if (run.execution_ref, run.trace_ref, run.ingestion_trace_ref) != expected:
            raise ExportIntegrityError("The related file paths do not match the run.")
        required.update(expected)
        execution = load_role_record(_read(content, run.execution_ref), RoleExecutionRecord)
        attempts.append(RoleAttemptResult(run, execution, sources[run.config_id],
            load_five_role_trace_json(_read(content, run.trace_ref)),
            load_five_role_trace_json(_read(content, run.ingestion_trace_ref))))
    checked_attempts = tuple(attempts)
    if required != paths or manifest.missing_or_unexecuted != _missing(plan, checked_attempts):
        raise ExportIntegrityError("unexpected artifacts or missing-cell declaration")
    _check_attempts(plan, checked_attempts, manifest.in_flight)
    replayed = 0
    for attempt in checked_attempts:
        replayed += await replay_completed_roles(configs[attempt.record.config_id], attempt, environment)
    return VerifiedRoleExport(manifest, checked_attempts, replayed, content)


async def save_role_archive(directory: Path, *, plan: RoleExecutionPlan,
    attempts: tuple[RoleAttemptResult, ...], environment: RoleAttemptEnvironment,
    export_id: str, created_at: str, checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None, in_flight: ReservedAttempt | None = None,
    checkpoint: bool = False,
) -> VerifiedRoleExport:
    if directory.exists() or directory.is_symlink():
        _entry_mode(directory)
    _require_empty_target(directory)
    if not checkpoint and in_flight is not None:
        raise ExportIntegrityError("an unfinished reservation belongs in a checkpoint")
    _check_attempts(plan, attempts, in_flight)
    files: dict[str, bytes] = {}
    configs = []
    for config in plan.configs:
        path = f"configs/{config.config_id}.json"
        configs.append(path)
        _add(files, path, typed_bytes(config), load_five_role_settings_json)
        _add(files, f"sources/{config.config_id}.json", typed_bytes(role_source(config, environment)), None)
    runs = []
    for attempt in attempts:
        run = attempt.record
        path = f"runs/{run.run_id}/run-record.json"
        runs.append(path)
        _add(files, path, typed_bytes(run), lambda raw: load_role_record(raw, FiveRoleRunRecord))
        _add(files, run.execution_ref, _json_bytes(attempt.execution.model_dump(mode="json", exclude_unset=True)), lambda raw: load_role_record(
            raw, RoleExecutionRecord))
        _add(files, run.trace_ref, typed_bytes(attempt.action_trace), load_five_role_trace_json)
        _add(files, run.ingestion_trace_ref, typed_bytes(attempt.ingestion_trace), load_five_role_trace_json)
    manifest = FiveRoleManifest(schema_id=ROLE_RUN_MANIFEST, export_id=export_id,
        created_at=created_at, plan=plan, config_refs=tuple(configs), runs=tuple(runs),
        artifact_index=tuple(ArtifactEntry(path=p, sha256=hash_bytes(data)) for p, data in files.items()),
        missing_or_unexecuted=_missing(plan, attempts), checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight, result_refs=())
    files[MANIFEST_PATH] = typed_bytes(manifest)
    async def inspect(path: Path) -> VerifiedRoleExport:
        return await verify_role_export(path, environment=environment, expected_plan=plan)

    if checkpoint:
        return await publish_inspected_files(directory, files, inspect)
    return await save_checked_final_result(
        directory, files, inspect, kind=FIXED_RESULT_KIND, entry=MANIFEST_PATH,
    )


async def save_role_result(
    directory: Path, checked: VerifiedRoleExport, *, environment: RoleAttemptEnvironment,
) -> VerifiedRoleExport:
    if checked.manifest.in_flight is not None:
        raise ExportIntegrityError("an unfinished reservation belongs in a checkpoint")

    async def inspect(path: Path) -> VerifiedRoleExport:
        return await verify_role_export(path, environment=environment, expected_plan=checked.manifest.plan)

    return await promote_completed_archive(
        directory, checked.content, inspect, kind=FIXED_RESULT_KIND, entry=MANIFEST_PATH,
    )
