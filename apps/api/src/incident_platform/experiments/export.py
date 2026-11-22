"""Write one batch export: configs, run records, artifacts and the manifest (§5.5).

An export directory is written once. Historical artifacts are never overwritten
(PLAN-04 §3), so writing into a non-empty directory is refused. Files are written to
a sibling staging directory that is renamed into place only when complete, so a failed
export leaves nothing behind.
"""

import hashlib
import json
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.batch import (
    PilotBatchPlan,
    _plan_matrix_problem,
    derive_configs,
)
from incident_platform.experiments.paired_records import RunRecordV3
from incident_platform.experiments.pilot_records import ExperimentConfigV2, RunRecordV2
from incident_platform.experiments.records import (
    EXPORT_MANIFEST_SCHEMA_ID,
    RECORD_SCHEMA_VERSION,
    TRACE_RECORD_SCHEMA_ID,
    ArtifactEntry,
    ExperimentConfig,
    ExportManifest,
    MissingRun,
    RunRecord,
    TraceRecord,
    load_experiment_config_json,
    load_export_manifest_json,
    load_run_record_json,
    load_trace_record_json,
    path_safe_id,
)
from incident_platform.experiments.runner import (
    AttemptArtifacts,
    AttemptResult,
    effective_seed,
    seed_support,
)
from incident_platform.inference.model import InferenceRequest
from incident_platform.scenario.catalog import ValidatedCatalog

_Config = ExperimentConfig | ExperimentConfigV2
_Record = RunRecord | RunRecordV2 | RunRecordV3


class _AttemptView(Protocol):
    @property
    def record(self) -> _Record: ...

    @property
    def artifacts(self) -> AttemptArtifacts: ...


@dataclass(frozen=True)
class _VerifiedBatch:
    manifest: ExportManifest
    configs: dict[str, _Config]
    records: tuple[_Record, ...]
    content: dict[str, bytes]


MANIFEST_PATH = "manifest.json"


class ExportExistsError(FileExistsError):
    """The export directory already holds files; exports are immutable."""


def build_manifest(
    *,
    plan: PilotBatchPlan,
    export_id: str,
    created_at: UtcTimestamp,
    configs: tuple[ExperimentConfig, ...],
    attempts: tuple[AttemptResult, ...],
    artifact_index: tuple[ArtifactEntry, ...],
    missing_reason: str,
) -> ExportManifest:
    return _build_manifest(
        plan=plan,
        export_id=export_id,
        created_at=created_at,
        configs=configs,
        attempts=attempts,
        artifact_index=artifact_index,
        missing_reason=missing_reason,
    )


def _build_manifest(
    *,
    plan: PilotBatchPlan,
    export_id: str,
    created_at: UtcTimestamp,
    configs: tuple[_Config, ...],
    attempts: tuple[_AttemptView, ...],
    artifact_index: tuple[ArtifactEntry, ...],
    missing_reason: str,
) -> ExportManifest:
    """Every planned config appears: as attempts, or in `missing_or_unexecuted`.

    `configs` must be exactly the frozen plan's matrix, and `planned_run_count` comes from
    the plan, so a truncated configuration tuple cannot export as a complete batch.
    """
    problem = _plan_matrix_problem(plan, configs)
    if problem is not None:
        raise ValueError(problem)
    attempted = {attempt.record.config_id for attempt in attempts}
    unknown = attempted - {config.config_id for config in configs}
    if unknown:
        raise ValueError(f"attempts reference unplanned configurations: {sorted(unknown)}")
    return ExportManifest(
        schema_id=EXPORT_MANIFEST_SCHEMA_ID,
        schema_version=RECORD_SCHEMA_VERSION,
        export_id=export_id,
        suite_id=plan.suite_id,
        batch_id=plan.batch_id,
        batch_kind="dev_pilot",
        created_at=created_at,
        planned_run_count=len(plan.instances) * plan.repetitions,
        config_refs=tuple(_config_path(config.config_id) for config in configs),
        runs=tuple(_run_record_path(attempt.record.run_id) for attempt in attempts),
        artifact_index=artifact_index,
        # Scores and CSVs come from the pilot scorer (#77, on main) once it is wired in.
        result_refs=(),
        missing_or_unexecuted=tuple(
            MissingRun(config_id=config.config_id, reason=missing_reason)
            for config in configs
            if config.config_id not in attempted
        ),
    )


def write_batch_export(
    directory: Path,
    *,
    plan: PilotBatchPlan,
    catalog: ValidatedCatalog,
    export_id: str,
    created_at: UtcTimestamp,
    attempts: tuple[AttemptResult, ...],
    missing_reason: str = "not executed in this batch",
) -> ExportManifest:
    """Write all files, then `manifest.json` indexing each with its SHA-256.

    The configurations are derived from the plan and catalog, never taken from the
    caller. Every run's artifacts must sit at its own layout paths (§5), and no two
    files may share a path, even by letter case, so no file can replace another. The
    staged export is read back with `verify_batch_export` before it is published.
    """
    path_safe_id(export_id)
    return _write_batch_export(
        directory,
        plan=plan,
        export_id=export_id,
        created_at=created_at,
        configs=derive_configs(plan, catalog),
        attempts=attempts,
        missing_reason=missing_reason,
        config_reader=load_experiment_config_json,
        record_reader=load_run_record_json,
        config_bytes=_json_bytes,
        record_bytes=_json_bytes,
        extra_files={},
        verify=verify_batch_export,
    )


def _write_batch_export(
    directory: Path,
    *,
    plan: PilotBatchPlan,
    export_id: str,
    created_at: UtcTimestamp,
    configs: tuple[_Config, ...],
    attempts: tuple[_AttemptView, ...],
    missing_reason: str,
    config_reader: Callable[[bytes], _Config],
    record_reader: Callable[[bytes], _Record],
    config_bytes: Callable[[_Config], bytes],
    record_bytes: Callable[[_Record], bytes],
    extra_files: Mapping[str, tuple[bytes, Callable[[bytes], object]]],
    verify: Callable[[Path], ExportManifest],
) -> ExportManifest:
    path_safe_id(export_id)
    _require_empty_target(directory)
    by_id = {config.config_id: config for config in configs}
    files: dict[str, bytes] = {}
    for config in configs:
        _add(files, _config_path(config.config_id), config_bytes(config), config_reader)
    for path, (content, reader) in extra_files.items():
        _add(files, path, content, reader)
    lineage = _RetryLineage()
    for attempt in attempts:
        record = attempt.record
        _check_attempt(record, attempt.artifacts, by_id)
        artifacts = attempt.artifacts
        refs = record.artifact_refs
        _add(files, _run_record_path(record.run_id), record_bytes(record), record_reader)
        trace = TraceRecord(
            schema_id=TRACE_RECORD_SCHEMA_ID,
            schema_version=RECORD_SCHEMA_VERSION,
            run_id=record.run_id,
            trace_id=record.trace_id,
            incident_id=record.incident_id,
            scenario_run=artifacts.scenario_run,
            reasoning_input=artifacts.reasoning_input,
            calls=artifacts.trace,
        )
        _add(files, refs.trace, _json_bytes(trace), load_trace_record_json)
        raw = artifacts.raw_output.encode("utf-8") if artifacts.raw_output is not None else None
        _check_output(record, trace, raw)
        lineage.add(record, trace, by_id[record.config_id])
        if refs.raw_output is not None and artifacts.raw_output is not None:
            _add(files, refs.raw_output, artifacts.raw_output.encode("utf-8"), None)
    index = tuple(
        ArtifactEntry(path=path, sha256=hashlib.sha256(content).hexdigest())
        for path, content in sorted(files.items())
    )
    manifest = _build_manifest(
        plan=plan,
        export_id=export_id,
        created_at=created_at,
        configs=configs,
        attempts=attempts,
        artifact_index=index,
        missing_reason=missing_reason,
    )
    _add(files, MANIFEST_PATH, _json_bytes(manifest), load_export_manifest_json)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.partial-", dir=directory.parent))
    try:
        for path, content in files.items():
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        verify(staging)
        _require_empty_target(directory)
        if directory.exists():
            directory.rmdir()
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


class ExportIntegrityError(ValueError):
    """An export's files do not form one consistent, fully indexed batch (§5.5)."""


def verify_batch_export(directory: Path) -> ExportManifest:
    """Read an export back and check that every manifest reference resolves to the
    intended artifact (experiment contract §5.5, review of #87):

    - the files on disk are exactly the indexed ones, each with its digest;
    - every config and run record reads through its exact-version reader at its layout
      path, and every run's trace and raw output sit at its own layout paths;
    - every run belongs to a listed configuration and carries its identities, retries
      follow its frozen policy/input, and raw output matches its own trace completion;
    - every configuration is run or listed as missing.
    """
    return _verify_batch_export(
        directory, config_reader=load_experiment_config_json, record_reader=load_run_record_json
    ).manifest


def _verify_batch_export(
    directory: Path,
    *,
    config_reader: Callable[[bytes], _Config],
    record_reader: Callable[[bytes], _Record],
) -> _VerifiedBatch:
    # Inventory before reading even the manifest: rglob/is_file would follow a
    # linked file or Windows junction outside the retained export.
    on_disk = _export_files(directory) - {MANIFEST_PATH}
    manifest = load_export_manifest_json((directory / MANIFEST_PATH).read_bytes())
    indexed = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if on_disk != set(indexed):
        raise ExportIntegrityError(
            f"files and index differ: unindexed {sorted(on_disk - set(indexed))}, "
            f"missing {sorted(set(indexed) - on_disk)}"
        )
    content = {path: (directory / path).read_bytes() for path in sorted(on_disk)}
    for path, digest in indexed.items():
        if hashlib.sha256(content[path]).hexdigest() != digest:
            raise ExportIntegrityError(f"{path}: content does not match its indexed digest")

    def indexed_file(path: str) -> bytes:
        if path not in content:
            raise ExportIntegrityError(f"{path}: referenced but not in the export")
        return content[path]

    configs: dict[str, _Config] = {}
    for path in manifest.config_refs:
        config = config_reader(indexed_file(path))
        if path != _config_path(config.config_id):
            raise ExportIntegrityError(f"{path}: holds configuration {config.config_id!r}")
        if (config.suite_id, config.batch_id) != (manifest.suite_id, manifest.batch_id):
            raise ExportIntegrityError(f"{path}: belongs to another suite or batch")
        configs[config.config_id] = config
    executed: set[str] = set()
    lineage = _RetryLineage()
    records: list[_Record] = []
    for path in manifest.runs:
        record = record_reader(indexed_file(path))
        records.append(record)
        if path != _run_record_path(record.run_id):
            raise ExportIntegrityError(f"{path}: holds run {record.run_id!r}")
        _check_attempt(record, None, configs)
        refs = record.artifact_refs
        trace = load_trace_record_json(indexed_file(refs.trace))
        if (trace.run_id, trace.trace_id, trace.incident_id) != (
            record.run_id,
            record.trace_id,
            record.incident_id,
        ):
            raise ExportIntegrityError(f"{refs.trace}: traces another run")
        raw = indexed_file(refs.raw_output) if refs.raw_output is not None else None
        _check_output(record, trace, raw)
        lineage.add(record, trace, configs[record.config_id])
        executed.add(record.config_id)
    missing = {entry.config_id for entry in manifest.missing_or_unexecuted}
    if missing & executed or missing | executed != set(configs):
        raise ExportIntegrityError("every configuration must be either run or listed as missing")
    if manifest.planned_run_count != len(configs):
        raise ExportIntegrityError("planned_run_count differs from the listed configurations")
    return _VerifiedBatch(manifest, configs, tuple(records), content)


def _entry_mode(path: Path) -> int:
    info = path.lstat()
    reparse = (getattr(info, "st_file_attributes", 0) or 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    )
    if stat.S_ISLNK(info.st_mode) or path.is_junction() or reparse:
        raise ExportIntegrityError(f"{path.name}: linked export entries are not allowed")
    return info.st_mode


def _export_files(directory: Path) -> set[str]:
    """Inspect ordinary directories/files without descending through links, following
    the catalog/gold boundary convention. This is not an adversarial filesystem-race
    guarantee: the archive must remain stable while it is verified.
    """
    if not stat.S_ISDIR(_entry_mode(directory)):
        raise ExportIntegrityError("the export root must be an ordinary directory")
    found: set[str] = set()
    pending = [directory]
    while pending:
        for path in sorted(pending.pop().iterdir()):
            mode = _entry_mode(path)
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                found.add(path.relative_to(directory).as_posix())
            else:
                raise ExportIntegrityError(f"{path.name}: export entry is not a regular file")
    return found


def _check_attempt(
    record: _Record,
    artifacts: AttemptArtifacts | None,
    configs: Mapping[str, _Config],
) -> None:
    """One run's relationships: its configuration and its own artifact paths.

    `artifacts` is given when writing, so a reference without content (or content
    without a reference) is refused too.
    """
    config = configs.get(record.config_id)
    if config is None:
        raise ExportIntegrityError(
            f"run {record.run_id}: attempts reference unplanned configurations: "
            f"{[record.config_id]}"
        )
    scenario = config.scenario
    if (
        record.suite_id,
        record.batch_id,
        record.config_hash,
        record.shared_factors_fingerprint,
        record.scenario_id,
        record.scenario_version,
        record.scenario_instance_id,
        record.evidence_variant,
        record.repetition_index,
    ) != (
        config.suite_id,
        config.batch_id,
        config.config_hash,
        config.shared_factors_fingerprint,
        scenario.scenario_id,
        scenario.scenario_version,
        scenario.scenario_instance_id,
        scenario.evidence_variant,
        config.repetition_index,
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: its identities differ from configuration {config.config_id}"
        )
    refs = record.artifact_refs
    own = f"runs/{record.run_id}/"
    has_raw = refs.raw_output is not None if artifacts is None else artifacts.raw_output is not None
    expected = (own + "trace.json", own + "raw-output.txt" if has_raw else None, None)
    if (refs.trace, refs.raw_output, refs.validated_output) != expected:
        raise ExportIntegrityError(
            f"run {record.run_id}: artifact references must be its own trace.json and "
            "raw-output.txt (when there is output); no validated output is produced yet"
        )


def _check_output(record: _Record, trace: TraceRecord, raw: bytes | None) -> None:
    # This B1 runner makes one inference call per attempt. Multiple calls would make
    # the source of its single raw-output artifact ambiguous (B1-01 §1, §3).
    if len(trace.calls) > 1:
        raise ExportIntegrityError(f"run {record.run_id}: B1 has more than one inference call")
    if trace.calls and trace.reasoning_input is None:
        raise ExportIntegrityError(f"run {record.run_id}: inference call has no reasoning input")
    if trace.calls and trace.reasoning_input is not None:
        call, request = trace.calls[0], trace.reasoning_input
        # InferencePort copies these identities from the request. The provider's
        # resolved model/effective settings remain separate observed facts.
        for name, actual, requested_identity in (
            ("call_id", call.call_id, request.call_id),
            ("context", call.context, request.context),
            ("requested_model", call.requested_model, request.model),
        ):
            if actual != requested_identity:
                raise ExportIntegrityError(
                    f"run {record.run_id}: inference result {name} differs from its request"
                )
    completion = trace.calls[0].completion_text if trace.calls else None
    _check_outcome(record, trace, completion)
    expected = completion.encode("utf-8") if completion is not None else None
    if raw != expected:
        raise ExportIntegrityError(
            f"run {record.run_id}: raw output differs from its trace completion"
        )


def _check_outcome(record: _Record, trace: TraceRecord, completion: str | None) -> None:
    # These branches mirror runner._execute. Cancellation and runner errors can
    # happen before inference, during a call, or after a completed call in validation.
    expected_status = (
        "completed"
        if record.execution_status == "completed"
        else {
            "invalid_output": "completed",
            "inference_rejected": "rejected",
            "provider_error": "provider_error",
            "timeout": "timeout",
        }.get(record.failure_class or "")
    )
    if expected_status is not None and (
        trace.reasoning_input is None
        or len(trace.calls) != 1
        or trace.calls[0].status != expected_status
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: outcome requires one {expected_status} inference result "
            "with its reasoning input"
        )
    if record.execution_status == "completed" and completion is None:
        raise ExportIntegrityError(f"run {record.run_id}: completed outcome requires a completion")
    if record.failure_class == "scenario_failed" and (
        trace.reasoning_input is not None or trace.calls
    ):
        raise ExportIntegrityError(f"run {record.run_id}: scenario failure precedes inference")
    for name, measured, expected in (
        ("agent_calls", record.usage.agent_calls, int(trace.reasoning_input is not None)),
        ("llm_calls", record.usage.llm_calls, sum(call.adapter_invoked for call in trace.calls)),
        ("tool_calls", record.usage.tool_calls, 0),
        ("retrieval_calls", record.usage.retrieval_calls, 0),
    ):
        # An unavailable measurement stays unknown; a reported count must agree
        # with the application-owned request/call trace, including rejected calls.
        if measured.availability == "reported" and measured.value != expected:
            raise ExportIntegrityError(
                f"run {record.run_id}: reported {name} differs from its trace"
            )
    _check_observations(record, trace)


def _check_observations(record: _Record, trace: TraceRecord) -> None:
    call = trace.calls[0] if trace.calls else None
    if record.seed_support != "unknown" and (
        record.seed_support != seed_support(call) or record.seed != effective_seed(call)
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: recorded seed differs from its trace observation"
        )
    for name, measured, observed in (
        ("input_tokens", record.usage.input_tokens, call.usage.input_tokens if call else None),
        ("output_tokens", record.usage.output_tokens, call.usage.output_tokens if call else None),
        (
            "provider_latency_ms",
            record.usage.provider_latency_ms,
            call.usage.provider_latency_ms if call else None,
        ),
    ):
        if measured.availability == "reported" and (
            observed is None
            or observed.availability != "reported"
            or measured.value != observed.value
        ):
            raise ExportIntegrityError(
                f"run {record.run_id}: reported {name} differs from its trace observation"
            )


@dataclass
class _RetryLineage:
    """Validate the sequential retry policy once per attempt at both export boundaries.

    A single chain per frozen configuration prevents a second root or a fork from
    resetting the policy's attempt limit. Keeping its tip/count makes this linear in
    the number of exported attempts, without walking every predecessor again.
    """

    records: dict[str, _Record] = field(default_factory=dict)
    tips: dict[str, tuple[_Record, int]] = field(default_factory=dict)
    inputs: dict[str, tuple[object, ...]] = field(default_factory=dict)

    def add(self, record: _Record, trace: TraceRecord, config: _Config) -> None:
        _check_request(record, trace.reasoning_input, config)
        previous = self.tips.get(record.config_id)
        count = 1
        if record.retry_of_run_id is None:
            if previous is not None:
                raise ExportIntegrityError(
                    f"run {record.run_id}: configuration already has an original attempt"
                )
        else:
            parent = self.records.get(record.retry_of_run_id)
            if parent is None:
                raise ExportIntegrityError(
                    f"run {record.run_id}: retries a run not exported before it"
                )
            if (parent.config_id, parent.incident_id) != (record.config_id, record.incident_id):
                raise ExportIntegrityError(
                    f"run {record.run_id}: retries another configuration or incident"
                )
            if previous is None or previous[0].run_id != parent.run_id:
                raise ExportIntegrityError(f"run {record.run_id}: retries a superseded attempt")
            policy = config.common_factors.inference.retry
            if parent.failure_class not in policy.retry_on:
                raise ExportIntegrityError(
                    f"run {record.run_id}: parent is not a retryable failed attempt"
                )
            count = previous[1] + 1
            if count > policy.max_attempts:
                raise ExportIntegrityError(f"run {record.run_id}: exceeds the retry policy limit")
            if datetime.fromisoformat(record.started_at) < datetime.fromisoformat(
                parent.finished_at
            ):
                raise ExportIntegrityError(
                    f"run {record.run_id}: starts before its parent finishes"
                )
        current_input = _retry_input(trace.reasoning_input)
        if current_input is not None:
            frozen_input = self.inputs.get(record.config_id)
            if frozen_input is not None and current_input != frozen_input:
                raise ExportIntegrityError(f"run {record.run_id}: reasoning input differs in retry")
            # A scenario failure can precede inference, so compare every available
            # request in the chain rather than requiring an absent parent request.
            self.inputs[record.config_id] = current_input
        self.records[record.run_id] = record
        self.tips[record.config_id] = (record, count)


def _check_request(record: _Record, request: InferenceRequest | None, config: _Config) -> None:
    if request is None:  # Scenario failure can occur before an inference input exists.
        return
    inference = config.common_factors.inference
    # The request contains the requested seed. The provider's applied seed/model
    # resolution is an observation and can be unavailable or provider-managed.
    expected_settings = inference.settings.model_copy(
        update={"seed": config.randomness.requested_seed}
    )
    for field_name, actual, expected in (
        ("model", request.model, config.common_factors.model),
        ("settings", request.settings, expected_settings),
        ("prompt", request.prompt, config.configuration_specific.prompt),
        ("timeout_ms", request.timeout_ms, inference.timeout_ms),
    ):
        if actual != expected:
            raise ExportIntegrityError(
                f"run {record.run_id}: request {field_name} differs from its frozen configuration"
            )
    if (
        request.context.state_version is not None
        or request.context.role is not None
        or request.allowed_tools
        or tuple(message.role for message in request.messages) != ("system", "user")
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: request differs from the B1 input boundary"
        )


def _retry_input(request: InferenceRequest | None) -> tuple[object, ...] | None:
    if request is None:
        return None
    messages = []
    for message in request.messages:
        text = message.content
        if message.role == "user":
            # b1_user_message uses sorted compact JSON, with the root run_id last.
            # Remove only that declared per-attempt slot; keep every other input
            # byte, including evidence, prompt, whitespace and Unicode, unchanged.
            slot = ',"run_id":' + json.dumps(request.context.run_id) + "}"
            if not text.endswith(slot):
                raise ExportIntegrityError("B1 input does not carry its own run_id slot")
            text = text.removesuffix(slot)
        messages.append((message.role, text))
    return (
        request.context.incident_id,
        request.context.state_version,
        request.context.role,
        request.model,
        request.settings,
        request.prompt,
        tuple(messages),
        request.allowed_tools,
        request.timeout_ms,
    )


def _require_empty_target(directory: Path) -> None:
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ExportExistsError(f"export target is not an empty directory: {directory.name}")


def _add(
    files: dict[str, bytes],
    path: str,
    content: bytes,
    reader: Callable[[bytes], object] | None,
) -> None:
    """Add one file, refusing a path already used, exactly or by letter case (it would
    replace that file, or collide on Windows and macOS). A controlled artifact is read
    back through its exact-version reader first (PLAN-04 §2.3)."""
    folded = path.casefold()
    clash = next((used for used in files if used.casefold() == folded), None)
    if clash is not None:
        raise ExportIntegrityError(f"export paths collide: {path!r} and {clash!r}")
    if reader is not None:
        reader(content)
    files[path] = content


def _config_path(config_id: str) -> str:
    return f"configs/{config_id}.json"


def _run_record_path(run_id: str) -> str:
    return f"runs/{run_id}/run-record.json"


def _json_bytes(value: object) -> bytes:
    document = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    text = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2)
    return (text + "\n").encode("utf-8")
