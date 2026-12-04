"""Read and save the published single-agent archive formats.

Verify each file and its place in the list before moving the complete archive into place.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceRunRecord,
    EvidenceRunSettings,
)
from incident_platform.experiments.runs.evidence_attempt import (
    AttemptArtifacts,
    effective_seed,
    seed_support,
)
from incident_platform.experiments.runs.evidence_batch import (
    EvidenceBatchPlan,
    _plan_matrix_problem,
)
from incident_platform.experiments.storage import publish_files
from incident_platform.experiments.storage.paired_records import RawAndStateRunRecord
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    EVIDENCE_CHECK_BATCH,
    EVIDENCE_RUN_MANIFEST_KIND,
    RUN_COMPLETED,
    RUN_FAILURE_TIMEOUT,
    SEED_UNKNOWN,
    ArtifactEntry,
    EvidenceRunManifest,
    MissingRun,
    TraceRecord,
    load_evidence_run_manifest_json,
    load_trace_record_json,
    path_safe_id,
)
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_REJECTED,
    CALL_TIMED_OUT,
    InferenceRequest,
)

_Config = EvidenceRunSettings
_Record = EvidenceRunRecord | RawAndStateRunRecord
ExportExistsError = publish_files.ExportExistsError
ExportIntegrityError = publish_files.ExportIntegrityError
_entry_mode = publish_files.check_archive_entry
_export_files = publish_files.list_archive_files
_require_empty_target = publish_files.require_empty_archive


class _AttemptView(Protocol):
    @property
    def record(self) -> _Record: ...

    @property
    def artifacts(self) -> AttemptArtifacts: ...


@dataclass(frozen=True)
class _VerifiedBatch:
    manifest: EvidenceRunManifest
    configs: dict[str, _Config]
    records: tuple[_Record, ...]
    content: dict[str, bytes]


MANIFEST_PATH = "manifest.json"


def _build_manifest(
    *,
    plan: EvidenceBatchPlan,
    export_id: str,
    created_at: UtcTimestamp,
    configs: tuple[_Config, ...],
    attempts: tuple[_AttemptView, ...],
    artifact_index: tuple[ArtifactEntry, ...],
    missing_reason: str,
) -> EvidenceRunManifest:
    """Every planned config appears: as attempts, or in `missing_or_unexecuted`.

    `configs` must be exactly the saved plan's matrix, and `planned_run_count` comes from
    the plan, so a truncated configuration tuple cannot export as a complete batch.
    """
    problem = _plan_matrix_problem(plan, configs)
    if problem is not None:
        raise ValueError(problem)
    attempted = {attempt.record.config_id for attempt in attempts}
    unknown = attempted - {config.config_id for config in configs}
    if unknown:
        raise ValueError(f"attempts reference unplanned configurations: {sorted(unknown)}")
    return EvidenceRunManifest(
        schema_id=EVIDENCE_RUN_MANIFEST_KIND,
        export_id=export_id,
        suite_id=plan.suite_id,
        batch_id=plan.batch_id,
        batch_kind=EVIDENCE_CHECK_BATCH,
        created_at=created_at,
        planned_run_count=len(plan.instances) * plan.repetitions,
        config_refs=tuple(_config_path(config.config_id) for config in configs),
        runs=tuple(_run_record_path(attempt.record.run_id) for attempt in attempts),
        artifact_index=artifact_index,
        result_refs=(),
        missing_or_unexecuted=tuple(
            MissingRun(config_id=config.config_id, reason=missing_reason)
            for config in configs
            if config.config_id not in attempted
        ),
    )


def _write_batch_export(
    directory: Path,
    *,
    plan: EvidenceBatchPlan,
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
    verify: Callable[[Path], EvidenceRunManifest],
    final_kind: str,
) -> EvidenceRunManifest:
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
            schema_id=ACTION_TRACE_KIND,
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
        ArtifactEntry(path=path, sha256=hash_bytes(content))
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
    _add(files, MANIFEST_PATH, _json_bytes(manifest), load_evidence_run_manifest_json)
    publish_files.save_final_result(directory, files, verify, kind=final_kind, entry=MANIFEST_PATH)
    return manifest


def _verify_batch_export(
    directory: Path,
    *,
    config_reader: Callable[[bytes], _Config],
    record_reader: Callable[[bytes], _Record],
    final_kind: str,
) -> _VerifiedBatch:
    # Inventory before reading even the manifest: rglob/is_file would follow a
    # linked file outside the saved export.
    on_disk = _export_files(directory, expected_kind=final_kind, expected_entry=MANIFEST_PATH) - {
        MANIFEST_PATH
    }
    manifest = load_evidence_run_manifest_json((directory / MANIFEST_PATH).read_bytes())
    indexed = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if on_disk != set(indexed):
        raise ExportIntegrityError(
            f"files and index differ: unindexed {sorted(on_disk - set(indexed))}, "
            f"missing {sorted(set(indexed) - on_disk)}"
        )
    content = {path: (directory / path).read_bytes() for path in sorted(on_disk)}
    for path, digest in indexed.items():
        if hash_bytes(content[path]) != digest:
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
        if config.batch_kind != manifest.batch_kind:
            raise ExportIntegrityError(f"{path}: batch kind differs from the manifest")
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


def _check_attempt(
    record: _Record,
    artifacts: AttemptArtifacts | None,
    configs: Mapping[str, _Config],
) -> None:
    """One run's relationships: its settings and the paths of its files.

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
        record.comparison_inputs_hash,
        record.scenario_id,
        record.scenario_input_id,
        record.scenario_instance_id,
        record.evidence_variant,
        record.repetition_index,
    ) != (
        config.suite_id,
        config.batch_id,
        config.config_hash,
        config.comparison_inputs_hash,
        scenario.scenario_id,
        scenario.scenario_input_id,
        scenario.scenario_instance_id,
        scenario.evidence_variant,
        config.repetition_index,
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: its identities differ from configuration {config.config_id}"
        )
    refs = record.artifact_refs
    run_prefix = f"runs/{record.run_id}/"
    has_raw = refs.raw_output is not None if artifacts is None else artifacts.raw_output is not None
    expected = (run_prefix + "trace.json", run_prefix + "raw-output.txt" if has_raw else None, None)
    if (refs.trace, refs.raw_output, refs.validated_output) != expected:
        raise ExportIntegrityError(
            f"Run {record.run_id} must link to its trace and any raw reply. "
            "This run does not save a validated reply."
        )


def _check_output(record: _Record, trace: TraceRecord, raw: bytes | None) -> None:
    # This B1 runner makes one inference call per attempt. Multiple calls would make
    # the source of its single raw-output artifact ambiguous.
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
        CALL_COMPLETED
        if record.execution_status == RUN_COMPLETED
        else {
            "invalid_output": CALL_COMPLETED,
            "inference_rejected": CALL_REJECTED,
            "provider_error": "provider_error",
            RUN_FAILURE_TIMEOUT: CALL_TIMED_OUT,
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
    if record.execution_status == RUN_COMPLETED and completion is None:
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
        # with the trace for model calls, including rejected calls.
        if measured.availability == "reported" and measured.value != expected:
            raise ExportIntegrityError(
                f"run {record.run_id}: reported {name} differs from its trace"
            )
    _check_observations(record, trace)


def _check_observations(record: _Record, trace: TraceRecord) -> None:
    call = trace.calls[0] if trace.calls else None
    if record.seed_support != SEED_UNKNOWN and (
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
    """Check retry order once per attempt when writing or reading an export.

    A single chain per saved configuration prevents a second root or a fork from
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
            saved_input = self.inputs.get(record.config_id)
            if saved_input is not None and current_input != saved_input:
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
                f"run {record.run_id}: request {field_name} differs from its saved configuration"
            )
    if (
        request.context.state_version is not None
        or request.context.role is not None
        or request.allowed_tools
        or tuple(message.role for message in request.messages) != ("system", "user")
    ):
        raise ExportIntegrityError(
            f"run {record.run_id}: request differs from the B1 evidence input"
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
                raise ExportIntegrityError("B1 input has no run ID field")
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


def _add(
    files: dict[str, bytes],
    path: str,
    content: bytes,
    reader: Callable[[bytes], object] | None,
) -> None:
    """Check the record and prevent path conflicts, including changes in letter case."""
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
