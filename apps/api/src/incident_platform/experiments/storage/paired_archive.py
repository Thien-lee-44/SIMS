"""Read and save paired runs using raw evidence and IncidentState.

The installed checkpoint store decides if a run can resume.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.baselines import B1, B2
from incident_platform.evidence.loader import dump_evidence, load_evidence_json
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.input_hashes import (
    check_and_encode_hash_input,
    verify_replay_origin,
)
from incident_platform.experiments.inputs.paired_hashes import check_raw_and_state_hashes
from incident_platform.experiments.inputs.paired_plan import (
    PAIRED_RUN_MANIFEST,
    PairedRunPlan,
    RawAndStateManifest,
    ReservedAttempt,
    build_execution_configs,
    configuration_flag,
    copy_run_plan,
    load_paired_manifest,
)
from incident_platform.experiments.inputs.role_settings import FiveRoleRunSettings
from incident_platform.experiments.runs.evidence_attempt import AttemptArtifacts, config_incident_id
from incident_platform.experiments.runs.paired_runner import PairedRunAttempt
from incident_platform.experiments.runs.run_from_evidence import b1_user_message
from incident_platform.experiments.storage.batch_export import (
    MANIFEST_PATH,
    ExportIntegrityError,
    _add,
    _check_output,
    _export_files,
    _json_bytes,
)
from incident_platform.experiments.storage.output_run_records import (
    SourceToolRunRecord,
    SourceToolRunSettings,
)
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    RawAndStateRunRecord,
    RawAndStateRunSettings,
    dump_raw_and_state_record,
    dump_raw_and_state_settings,
    load_raw_and_state_record_json,
    load_raw_and_state_settings_json,
)
from incident_platform.experiments.storage.promote_archive import promote_completed_archive
from incident_platform.experiments.storage.publish_files import (
    save_archive_files,
    save_final_result,
)
from incident_platform.experiments.storage.role_records import (
    FiveRoleRunRecord,
    RoleExecutionRecord,
)
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    FACTOR_NOT_USED,
    RUN_COMPLETED,
    RUN_FAILURE_CANCELLED,
    ArtifactEntry,
    MissingRun,
    TraceRecord,
    load_trace_record_json,
)
from incident_platform.experiments.storage.source_archive import (
    SourceArchiveDependencies,
    restore_source_history,
    source_history_files,
)
from incident_platform.experiments.storage.tool_run_records import CommonExecutionRecord
from incident_platform.inference.model import CALL_CANCELLED, InferenceRequest
from incident_platform.ingestion.service import record_from_submission
from incident_platform.output.acceptance_record import (
    acceptance_record,
    load_acceptance_record,
)
from incident_platform.output.full_acceptance import (
    FullAcceptanceBinding,
    FullAttemptAcceptance,
    full_attempt_context,
)
from incident_platform.output.policy import ACCEPTANCE_POLICY_ID, acceptance_policy_hash
from incident_platform.persistence.records import StateCommitReceipt
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_json
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import (
    REPLAY_COMPLETED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    ReplayConfig,
    build_submissions,
)
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import AddEvidenceRef, dump_state_delta, load_state_delta_json
from incident_platform.state.evidence_session import STATE_BUILDER_ID, EvidenceStateHistory
from incident_platform.state.loader import (
    dump_incident_state,
    load_incident_state_json,
)
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import apply_state_delta
from incident_platform.tracing.acceptance_trace import check_acceptance_trace
from incident_platform.tracing.inference import (
    InferenceTraceScope,
    _observation,
    _request_observation,
)
from incident_platform.tracing.loader import dump_raw_and_state_trace, load_raw_and_state_trace_json
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_REJECTED,
    TRACE_ACTION_SUCCEEDED,
    TRACE_CANCELLED_REASON,
    AgentActor,
    AvailableInput,
    ComponentActor,
    DeltaRef,
    FinishedEvent,
    FiveRoleTrace,
    InputRef,
    LlmOperation,
    NotCommitted,
    RawAndStateTrace,
    ReceiptClaim,
    StartedEvent,
    StateBasis,
    StateOperation,
    StateResult,
    UnavailableResult,
    ValidationOperation,
    VerificationOperation,
)

if TYPE_CHECKING:
    from incident_platform.experiments.storage.paired_checkpoints import CommittedCheckpoint


PAIRED_RESULT_KIND = "paired-run-batch"


@dataclass(frozen=True)
class CheckedRawAndStateExport:
    manifest: RawAndStateManifest
    configs: tuple[RawAndStateRunSettings, ...]
    attempts: tuple[PairedRunAttempt, ...]
    content: dict[str, bytes]


def _config_path(config_id: str) -> str:
    return f"configs/{config_id}.json"


def _source_path(config_id: str) -> str:
    return f"sources/{config_id}.json"


def _run_path(run_id: str) -> str:
    return f"runs/{run_id}/run-record.json"


def save_paired_archive(
    directory: Path,
    *,
    plan: PairedRunPlan,
    catalog: ValidatedCatalog,
    attempts: tuple[PairedRunAttempt, ...],
    export_id: str,
    created_at: str,
    checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None,
    in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    checkpoint: bool = False,
) -> RawAndStateManifest:
    return _save_paired_archive(
        directory, plan=plan, catalog=catalog, attempts=attempts, export_id=export_id,
        created_at=created_at, checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256, in_flight=in_flight,
        source_dependencies=source_dependencies, final=not checkpoint,
    )


def _save_paired_archive(
    directory: Path,
    *,
    plan: PairedRunPlan,
    catalog: ValidatedCatalog,
    attempts: tuple[PairedRunAttempt, ...],
    export_id: str,
    created_at: str,
    checkpoint_sequence: int = 0,
    parent_manifest_sha256: str | None = None,
    in_flight: ReservedAttempt | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
    _acceptance: FullAcceptanceBinding | None = None,
    final: bool = False,
) -> RawAndStateManifest:
    if final and in_flight is not None:
        raise ExportIntegrityError("an unfinished reservation belongs in a checkpoint")
    checked = copy_run_plan(plan)
    planned = build_execution_configs(checked, catalog)
    if _acceptance is None and (any(c.common_factors.validator.identity == ACCEPTANCE_POLICY_ID for c, _ in planned) or any(
        a.acceptance is not None for a in attempts
    )):
        raise ExportIntegrityError("full acceptance requires a registered acceptance companion archive")
    files: dict[str, bytes] = {}
    for config, source in planned:
        if _acceptance is not None:
            _acceptance = _acceptance.check_for_run(config)
        _add(
            files,
            _config_path(config.config_id),
            _json_bytes(dump_raw_and_state_settings(config)),
            load_raw_and_state_settings_json,
        )
        _add(
            files,
            _source_path(config.config_id),
            _json_bytes(source.model_dump(mode="json", exclude_unset=True)),
            load_scenario_json,
        )
    for attempt in attempts:
        record = attempt.record
        if record.configuration == B1 and attempt.state_history is not None:
            raise ExportIntegrityError("B1 cannot export a reasoning State history")
        run_prefix = f"runs/{record.run_id}/"
        if _acceptance is not None:
            if attempt.acceptance is None:
                raise ExportIntegrityError("pinned attempt lacks observed acceptance companion")
            companion = acceptance_record(record.run_id, record.incident_id, attempt.acceptance)
            _add(files, run_prefix + "acceptance.json", _json_bytes(companion), load_acceptance_record)
        _add(
            files,
            _run_path(record.run_id),
            _json_bytes(dump_raw_and_state_record(record)),
            load_raw_and_state_record_json,
        )
        execution = TraceRecord(
            schema_id=ACTION_TRACE_KIND,
            run_id=record.run_id,
            trace_id=record.trace_id,
            incident_id=record.incident_id,
            scenario_run=attempt.artifacts.scenario_run,
            reasoning_input=attempt.artifacts.reasoning_input,
            calls=attempt.artifacts.trace,
        )
        _add(files, run_prefix + "execution.json", _json_bytes(execution), load_trace_record_json)
        _add(
            files,
            record.artifact_refs.trace,
            _json_bytes(dump_raw_and_state_trace(attempt.action_trace)),
            load_raw_and_state_trace_json,
        )
        if attempt.artifacts.raw_output is not None:
            if record.artifact_refs.raw_output is None:
                raise ExportIntegrityError("The output has no saved file path.")
            _add(
                files, record.artifact_refs.raw_output, attempt.artifacts.raw_output.encode(), None
            )
        history = attempt.state_history
        if history is not None:
            for path, raw in source_history_files(run_prefix, history, source_dependencies).items():
                _add(files, path, raw, None)
            _add(
                files,
                run_prefix + "state/initial.json",
                _json_bytes(dump_incident_state(history.initial_state)),
                load_incident_state_json,
            )
            _add(
                files,
                run_prefix + "state/final.json",
                _json_bytes(dump_incident_state(history.current_state)),
                load_incident_state_json,
            )
            for index, delta in enumerate(history.accepted_deltas, 1):
                _add(
                    files,
                    run_prefix + f"state/deltas/{index:06d}.json",
                    _json_bytes(dump_state_delta(delta)),
                    load_state_delta_json,
                )
            for index, evidence in enumerate(history.stored_evidence_records, 1):
                _add(
                    files,
                    run_prefix + f"evidence/{index:06d}.json",
                    _json_bytes(dump_evidence(evidence)),
                    load_evidence_json,
                )
    attempted = {a.record.config_id for a in attempts}
    manifest = RawAndStateManifest(
        schema_id=PAIRED_RUN_MANIFEST,
        export_id=export_id,
        suite_id=checked.case_plan.suite_id,
        batch_id=checked.case_plan.batch_id,
        batch_kind="workflow_check",
        created_at=created_at,
        planned_run_count=len(planned),
        config_refs=tuple(_config_path(c.config_id) for c, _ in planned),
        runs=tuple(_run_path(a.record.run_id) for a in attempts),
        artifact_index=tuple(
            ArtifactEntry(path=p, sha256=hash_bytes(data))
            for p, data in sorted(files.items())
        ),
        result_refs=(),
        missing_or_unexecuted=tuple(
            MissingRun(config_id=c.config_id, reason="no committed execution result")
            for c, _ in planned
            if c.config_id not in attempted
        ),
        plan=checked,
        checkpoint_sequence=checkpoint_sequence,
        parent_manifest_sha256=parent_manifest_sha256,
        in_flight=in_flight,
    )
    _add(
        files,
        MANIFEST_PATH,
        _json_bytes(manifest.model_dump(mode="json", exclude_unset=True)),
        load_paired_manifest,
    )
    def inspect(path: Path) -> CheckedRawAndStateExport:
        return _verify_with_receipts(
            path, expected_plan=checked, source_dependencies=source_dependencies,
            _receipts=_receipts, _acceptance=_acceptance,
        )

    if final:
        save_final_result(directory, files, inspect, kind=PAIRED_RESULT_KIND, entry=MANIFEST_PATH)
    else:
        save_archive_files(directory, files, inspect)
    return manifest


async def save_paired_result(
    directory: Path,
    checkpoint: "CommittedCheckpoint",
    inspect: Callable[[Path], Awaitable[CheckedRawAndStateExport]],
) -> None:
    """Publish completed files using the approved checkpoint."""
    expected = checkpoint.verified
    if expected.manifest.in_flight is not None or expected.manifest.missing_or_unexecuted:
        raise ExportIntegrityError("a paired result requires all planned cells to finish")
    if _export_files(checkpoint.directory) != {MANIFEST_PATH, *expected.content}:
        raise ExportIntegrityError("the committed checkpoint files changed")
    raw = (checkpoint.directory / MANIFEST_PATH).read_bytes()
    if hash_bytes(raw) != checkpoint.manifest_sha256:
        raise ExportIntegrityError("the committed checkpoint manifest changed")
    files = {**expected.content, MANIFEST_PATH: raw}

    async def check_result(path: Path) -> CheckedRawAndStateExport:
        checked = await inspect(path)
        if checked != expected:
            raise ExportIntegrityError("the result differs from the committed checkpoint")
        return checked

    await promote_completed_archive(
        directory, files, check_result, kind=PAIRED_RESULT_KIND, entry=MANIFEST_PATH,
    )


def check_saved_paired_runs(
    directory: Path, *, expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
) -> CheckedRawAndStateExport:
    return _verify_with_receipts(
        directory, expected_plan=expected_plan, source_dependencies=source_dependencies,
    )


def _verify_with_receipts(
    directory: Path, *, expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
    _acceptance: FullAcceptanceBinding | None = None,
    checkpoint: bool = False,
) -> CheckedRawAndStateExport:
    try:
        return _check_paired_archive(
            directory, expected_plan=expected_plan, source_dependencies=source_dependencies,
            _receipts=_receipts, _acceptance=_acceptance, checkpoint=checkpoint,
        )
    except KeyError as error:
        raise ExportIntegrityError("a required indexed artifact is unavailable") from error


def _check_paired_archive(
    directory: Path, *, expected_plan: PairedRunPlan | None = None,
    source_dependencies: SourceArchiveDependencies | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
    _acceptance: FullAcceptanceBinding | None = None,
    checkpoint: bool = False,
) -> CheckedRawAndStateExport:
    disk = (
        _export_files(directory) if checkpoint else
        _export_files(directory, expected_kind=PAIRED_RESULT_KIND, expected_entry=MANIFEST_PATH)
    )
    if MANIFEST_PATH not in disk:
        raise ExportIntegrityError("bundle has no manifest")
    manifest = load_paired_manifest((directory / MANIFEST_PATH).read_bytes())
    if expected_plan is not None and manifest.plan != copy_run_plan(expected_plan):
        raise ExportIntegrityError("bundle differs from the independent saved execution plan")
    plan = manifest.plan
    if (manifest.suite_id, manifest.batch_id) != (
        plan.case_plan.suite_id,
        plan.case_plan.batch_id,
    ):
        raise ExportIntegrityError("manifest belongs to another saved plan")
    expected_ids = plan.expected_ids()
    if manifest.config_refs != tuple(_config_path(cid) for cid in expected_ids):
        raise ExportIntegrityError("The export does not list all planned cases in order.")
    if manifest.planned_run_count != len(expected_ids) or manifest.result_refs:
        raise ExportIntegrityError("invalid planned count or unsupported quality/scoring result")
    indexed = {entry.path: entry.sha256 for entry in manifest.artifact_index}
    if disk != set(indexed) | {MANIFEST_PATH} or len({p.casefold() for p in disk}) != len(disk):
        raise ExportIntegrityError("bundle inventory differs from its exact index")
    content = {p: (directory / p).read_bytes() for p in sorted(indexed)}
    for path, digest in indexed.items():
        if hash_bytes(content[path]) != digest:
            raise ExportIntegrityError("indexed content digest mismatch")
    allowed: set[str] = set()
    configs: list[RawAndStateRunSettings] = []
    sources: dict[str, ScenarioDefinition] = {}
    by_id: dict[str, RawAndStateRunSettings] = {}
    controlled_sources: dict[tuple[str, str, str], bytes] = {}
    for path in manifest.config_refs:
        config = load_raw_and_state_settings_json(content[path])
        if _acceptance is not None:
            _acceptance = _acceptance.check_for_run(config)
        elif config.common_factors.validator.identity == ACCEPTANCE_POLICY_ID:
            raise ExportIntegrityError("full acceptance requires a registered acceptance companion archive")
        if path != _config_path(config.config_id) or config.config_id in by_id:
            raise ExportIntegrityError("configuration cell/path is repeated or foreign")
        source_path = _source_path(config.config_id)
        source = load_scenario_json(content[source_path])
        _check_config(config, source, plan)
        source_identity = (source.scenario_id, source.scenario_input_id, source.evidence_variant)
        complete_source = check_and_encode_hash_input(source.model_dump(mode="json", exclude_unset=True))
        if controlled_sources.setdefault(source_identity, complete_source) != complete_source:
            raise ExportIntegrityError(
                "one controlled scenario identity has differing full sources"
            )
        configs.append(config)
        by_id[config.config_id] = config
        sources[config.config_id] = source
        allowed.update((path, source_path))
    attempts: list[PairedRunAttempt] = []
    run_ids: set[str] = set()
    trace_ids: set[str] = set()
    tips: dict[str, list[PairedRunAttempt]] = {}
    for path in manifest.runs:
        record = load_raw_and_state_record_json(content[path])
        if path != _run_path(record.run_id) or record.config_id not in by_id:
            raise ExportIntegrityError("foreign attempt or run path")
        if record.run_id.casefold() in run_ids or record.trace_id in trace_ids:
            raise ExportIntegrityError("attempt identities collide")
        run_ids.add(record.run_id.casefold())
        trace_ids.add(record.trace_id)
        config = by_id[record.config_id]
        attempt, paths = _read_attempt(
            record, config, sources[record.config_id], plan, content, source_dependencies, _receipts, _acceptance,
        )
        _check_lineage(attempt, config, tips.setdefault(record.config_id, []))
        tips[record.config_id].append(attempt)
        attempts.append(attempt)
        allowed.update(paths)
    executed = set(tips)
    missing = {entry.config_id for entry in manifest.missing_or_unexecuted}
    if missing & executed or missing | executed != set(expected_ids):
        raise ExportIntegrityError("Saved and missing cases must account for all planned cases.")
    if allowed != set(content):
        raise ExportIntegrityError("bundle contains an unregistered or missing artifact path")
    if manifest.in_flight is not None:
        reservation = manifest.in_flight
        if (
            reservation.config_id not in by_id
            or reservation.run_id.casefold() in run_ids
            or reservation.trace_id in trace_ids
        ):
            raise ExportIntegrityError("in-flight reservation is foreign or already completed")
        chain = tips.get(reservation.config_id, [])
        _check_retry_parent(reservation.retry_of_run_id, chain, by_id[reservation.config_id])
        for field in type(reservation.usage).model_fields:
            if getattr(reservation.usage, field).availability != "unavailable":
                raise ExportIntegrityError("uncommitted execution usage must remain unknown")
    return CheckedRawAndStateExport(manifest, tuple(configs), tuple(attempts), content)


def _check_config(
    config: RawAndStateRunSettings, source: ScenarioDefinition, plan: PairedRunPlan
) -> None:
    case_plan = plan.case_plan
    cell = (
        config.scenario.scenario_id,
        config.scenario.scenario_input_id,
        config.scenario.evidence_variant,
    )
    selected = {(c.scenario_id, c.scenario_input_id, c.evidence_variant) for c in case_plan.instances}
    if cell not in selected or config.config_id not in plan.expected_ids():
        raise ExportIntegrityError("configuration is outside the saved matrix")
    if not 1 <= config.repetition_index <= case_plan.repetitions:
        raise ExportIntegrityError("configuration repetition is outside the saved schedule")
    specific = next((s for s in plan.inputs if configuration_flag(s) == config.configuration), None)
    if (
        specific is None
        or config.configuration_specific != specific
        or config.common_factors != case_plan.common_factors
        or (config.suite_id, config.batch_id) != (case_plan.suite_id, case_plan.batch_id)
        or config.randomness.requested_seed != case_plan.seeds[config.repetition_index - 1]
        or config.randomness.seed_policy != case_plan.seed_policy
        or config.randomness.declared_seed_support != case_plan.declared_seed_support
    ):
        raise ExportIntegrityError("configuration differs from the saved execution inputs")
    from incident_platform.experiments.inputs.paired_hashes import raw_or_state_config_id
    from incident_platform.experiments.runs.evidence_batch import PlannedInstance

    expected_id = raw_or_state_config_id(
        PlannedInstance(scenario_id=cell[0], scenario_input_id=cell[1], evidence_variant=cell[2]),
        config.repetition_index,
        config.configuration,
    )
    if config.config_id != expected_id:
        raise ExportIntegrityError("configuration ID differs from its expected cell")
    check_raw_and_state_hashes(
        config,
        source,
        replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin),
    )


def _read_attempt(
    record: RawAndStateRunRecord,
    config: RawAndStateRunSettings,
    source: ScenarioDefinition,
    plan: PairedRunPlan,
    content: dict[str, bytes],
    source_dependencies: SourceArchiveDependencies | None = None,
    _receipts: dict[str, StateCommitReceipt] | None = None,
    _acceptance: FullAcceptanceBinding | None = None,
) -> tuple[PairedRunAttempt, set[str]]:
    for name in (
        "suite_id",
        "batch_id",
        "configuration",
        "config_hash",
        "comparison_inputs_hash",
        "repetition_index",
    ):
        if getattr(record, name) != getattr(config, name):
            raise ExportIntegrityError("attempt differs from its saved configuration")
    if (
        record.scenario_id,
        record.scenario_input_id,
        record.scenario_instance_id,
        record.evidence_variant,
    ) != (
        source.scenario_id,
        source.scenario_input_id,
        source.scenario_instance_id,
        source.evidence_variant,
    ) or record.incident_id != config_incident_id(config):
        raise ExportIntegrityError("attempt differs from its planned incident/source")
    run_prefix = f"runs/{record.run_id}/"
    refs = record.artifact_refs
    if refs.trace != run_prefix + "trace.json" or refs.validated_output is not None:
        raise ExportIntegrityError("attempt has foreign or unsupported artifact references")
    if refs.raw_output is not None and refs.raw_output != run_prefix + "raw-output.txt":
        raise ExportIntegrityError("The raw output path differs from the path for this attempt.")
    execution = load_trace_record_json(content[run_prefix + "execution.json"])
    action = load_raw_and_state_trace_json(content[refs.trace])
    if (execution.run_id, execution.trace_id, execution.incident_id) != (
        record.run_id,
        record.trace_id,
        record.incident_id,
    ) or (action.run_id, action.trace_id, action.incident_id) != (
        record.run_id,
        record.trace_id,
        record.incident_id,
    ):
        raise ExportIntegrityError("trace belongs to another attempt")
    if (
        action.config.config_id != config.config_id
        or action.config.config_hash != config.config_hash
        or (action.retry_of_run_id != record.retry_of_run_id or action.limits != plan.trace_limits)
    ):
        raise ExportIntegrityError("action trace differs from the saved execution")
    paths = {_run_path(record.run_id), run_prefix + "execution.json", refs.trace}
    raw = content[refs.raw_output] if refs.raw_output is not None else None
    if refs.raw_output is not None:
        paths.add(refs.raw_output)
    _check_output(record, execution, raw)
    available = _source_records(record, execution, config, source)
    history = None
    if config.configuration == B2:
        specific = config.configuration_specific
        if not isinstance(specific, B2ConfigurationSpecific) or record.final_state is None:
            raise ExportIntegrityError("B2 has no saved State identity")
        initial = load_incident_state_json(content[run_prefix + "state/initial.json"])
        final = load_incident_state_json(content[run_prefix + "state/final.json"])
        if initial != specific.initial_state_declarations.build(record.run_id, record.incident_id):
            raise ExportIntegrityError("initial State differs from its explicit declarations")
        delta_paths = sorted(p for p in content if p.startswith(run_prefix + "state/deltas/"))
        if len(delta_paths) != final.state_version or delta_paths != [
            run_prefix + f"state/deltas/{i:06d}.json" for i in range(1, len(delta_paths) + 1)
        ]:
            raise ExportIntegrityError("State delta files do not cover the saved version")
        deltas = tuple(load_state_delta_json(content[path]) for path in delta_paths)
        evidence_paths = sorted(p for p in content if p.startswith(run_prefix + "evidence/"))
        if evidence_paths != [
            run_prefix + f"evidence/{i:06d}.json" for i in range(1, len(evidence_paths) + 1)
        ]:
            raise ExportIntegrityError(
                "accepted evidence files are not a contiguous ordered sequence"
            )
        evidence = tuple(load_evidence_json(content[p]) for p in evidence_paths)
        if tuple(dump_evidence(e) for e in evidence) != tuple(
            dump_evidence(e) for e in available[: len(evidence)]
        ):
            raise ExportIntegrityError(
                "accepted evidence differs from the planned delivered prefix"
            )
        source_paths = {p for p in content if p.startswith(run_prefix + "state/sources/")}
        if source_paths:
            history, expected_sources = restore_source_history(
                run_prefix, initial, deltas, evidence, content, source_dependencies,
            )
            if source_paths != set(expected_sources) or any(
                content[path] != raw for path, raw in expected_sources.items()
            ):
                raise ExportIntegrityError("source companions differ from independent saved sources")
            uses_dt = bool(history.verified_dt_contexts) or any(
                t.evaluation.input.dt_contexts for t in history.verified_sop_evaluations
            )
            if (
                history.verified_sop_evaluations and config.common_factors.sop.status == FACTOR_NOT_USED
            ) or (uses_dt and config.common_factors.digital_twin.status == FACTOR_NOT_USED):
                raise ExportIntegrityError("saved sources contradict a declared nonapplicable factor")
            paths.update(source_paths)
        else:
            if len(evidence) < len(deltas) or len(evidence) > len(available):
                raise ExportIntegrityError("Saved state changes do not match the evidence.")
            for index, delta in enumerate(deltas):
                if (
                    len(delta.changes) != 1
                    or not isinstance(delta.changes[0], AddEvidenceRef)
                    or delta.changes[0].evidence_ref.evidence_id != evidence[index].evidence_id
                    or delta.actor.kind != "service"
                    or delta.actor.actor_id != STATE_BUILDER_ID
                    or delta.actor.role is not None
                ):
                    raise ExportIntegrityError(
                        "State history differs from the state built from the approved reports"
                    )
            history = EvidenceStateHistory(initial, deltas, final, record.final_state, evidence, (), ())
        replayed = replay_state_deltas(
            initial, deltas, expected_state_hash=record.final_state.state_hash.value
        )
        if (
            replayed.state != final or bind_incident_state(final) != record.final_state
            or history.current_state != final
        ):
            raise ExportIntegrityError("saved State and final binding diverge")
        paths.update((run_prefix + "state/initial.json", run_prefix + "state/final.json", *evidence_paths))
        paths.update(run_prefix + f"state/deltas/{i:06d}.json" for i in range(1, len(deltas) + 1))
    elif record.final_state is not None:
        raise ExportIntegrityError("B1 cannot include an incident state.")
    request = execution.reasoning_input
    observed = None
    if _acceptance is not None:
        companion = load_acceptance_record(content[run_prefix + "acceptance.json"])
        if (companion.run_id, companion.incident_id) != (record.run_id, record.incident_id):
            raise ExportIntegrityError("acceptance companion belongs to another run")
        observed = companion.restored()
        if acceptance_policy_hash(observed.bundle) != acceptance_policy_hash(_acceptance.bundle):
            raise ExportIntegrityError("acceptance companion differs from installed policy")
        expected_context = None if request is None else full_attempt_context(
            _acceptance, request, available, None if history is None else history.current_state,
        )
        if observed.context != expected_context:
            raise ExportIntegrityError("acceptance context differs from replayed inputs")
        check_acceptance_trace(record, execution, action, observed)
        paths.add(run_prefix + "acceptance.json")
    if request is not None:
        _check_request(request, record, config, plan, available, history, observed)
    _check_actions(record, execution, action, history, _receipts, observed)
    artifacts = AttemptArtifacts(
        execution.scenario_run, request, raw.decode() if raw is not None else None, execution.calls
    )
    return PairedRunAttempt(record, artifacts, source, history, action, observed), paths


def _source_records(
    record: RawAndStateRunRecord | FiveRoleRunRecord | SourceToolRunRecord,
    execution: TraceRecord | RoleExecutionRecord | CommonExecutionRecord,
    config: RawAndStateRunSettings | FiveRoleRunSettings | SourceToolRunSettings,
    source: ScenarioDefinition,
) -> tuple[AnyEvidenceRecord, ...]:
    info = execution.scenario_run
    raw = info.get("scenario_run")
    loaded = LoadedScenario(
        ScenarioRunContext(
            source.scenario_id,
            source.scenario_input_id,
            source.scenario_instance_id,
            source.evidence_variant,
            _source_path(config.config_id),
        ),
        source.events,
    )
    submissions = build_submissions(
        loaded,
        ReplayConfig(datetime.fromisoformat(config.common_factors.replay.replay_origin), "unpaced"),
        record.run_id,
    )
    if info.get("recorded") is False:
        if execution.reasoning_input is not None:
            raise ExportIntegrityError("inference has no recorded completed scenario")
        prefix = submissions
    else:
        if info.get("recorded") is not True or not isinstance(raw, dict):
            raise ExportIntegrityError("scenario observation is malformed")
        for name, value in (
            ("run_id", record.run_id),
            ("scenario_id", source.scenario_id),
            ("scenario_input_id", source.scenario_input_id),
            ("scenario_instance_id", source.scenario_instance_id),
            ("evidence_variant", source.evidence_variant),
        ):
            if raw.get(name) != value:
                raise ExportIntegrityError("recorded scenario differs from the planned source")
        origin = raw.get("run_origin")
        if not isinstance(origin, str):
            raise ExportIntegrityError("actual replay origin is unavailable")
        verify_replay_origin(config.common_factors.replay, source, datetime.fromisoformat(origin))
        outcomes = raw.get("outcomes")
        if (
            type(raw.get("planned_event_count")) is not int
            or raw.get("planned_event_count") != len(source.events)
            or not isinstance(outcomes, list)
            or len(outcomes) > len(source.events)
        ):
            raise ExportIntegrityError("invalid actual delivery prefix")
        for outcome, event in zip(outcomes, source.events):
            if (
                not isinstance(outcome, dict)
                or outcome.get("event_id") != event.event_id
                or type(outcome.get("sequence")) is not int
                or outcome.get("sequence") != event.sequence
            ):
                raise ExportIntegrityError("actual deliveries differ from the planned event prefix")
        if execution.reasoning_input is not None and (
            raw.get("execution_status") != REPLAY_COMPLETED
            or len(outcomes) != len(source.events)
            or any(not _accepted_outcome(o) for o in outcomes)
        ):
            raise ExportIntegrityError("inference cannot consume a partial or rejected scenario")
        registered = [
            submission
            for submission, outcome in zip(submissions, outcomes)
            if _accepted_outcome(outcome)
        ]
        # A failed submission may have registered its candidate before State application failed.
        if raw.get("failure_class") == "ingestion_error" and len(outcomes) < len(submissions):
            registered.append(submissions[len(outcomes)])
        prefix = tuple(registered)
    accepted_by_id: dict[str, AnyEvidenceRecord] = {}
    for submission in prefix:
        candidate = record_from_submission(submission)
        accepted_by_id.setdefault(candidate.evidence_id, candidate)
    return tuple(accepted_by_id.values())


def _check_request(
    request: InferenceRequest,
    record: RawAndStateRunRecord,
    config: RawAndStateRunSettings,
    plan: PairedRunPlan,
    evidence: tuple[AnyEvidenceRecord, ...],
    history: EvidenceStateHistory | None,
    acceptance: FullAttemptAcceptance | None = None,
) -> None:
    inference = config.common_factors.inference
    if (
        request.model != config.common_factors.model
        or request.settings
        != inference.settings.model_copy(update={"seed": config.randomness.requested_seed})
        or request.prompt != config.configuration_specific.prompt
        or request.timeout_ms != inference.timeout_ms
        or request.allowed_tools
        or tuple(message.role for message in request.messages) != ("system", "user")
        or request.messages[0].content != plan.prompt_for(config).system_text
        or request.context.role is not None
    ):
        raise ExportIntegrityError("reasoning request differs from the saved application inputs")
    if history is None:
        expected = b1_user_message(record.run_id, record.incident_id, evidence)
        version = None
    else:
        if sum(isinstance(change, AddEvidenceRef) for delta in history.accepted_deltas
               for change in delta.changes) != len(evidence):
            raise ExportIntegrityError("B2 inference cannot consume incomplete incident state")
        expected = json.dumps(
            {
                "current_state": dump_incident_state(history.current_state),
                "stored_evidence_records": [dump_evidence(e) for e in evidence],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        version = history.current_state.state_version
    if acceptance is not None:
        if acceptance.context is None:
            raise ExportIntegrityError("acceptance request lacks context")
        document = json.loads(expected)
        document["output_context"] = acceptance.context.model_dump(mode="json")
        expected = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if request.messages[1].content != expected or request.context.state_version != version:
        raise ExportIntegrityError(
            "the model input differs from the recorded state and evidence"
        )


def _check_state_actions(
    record: RawAndStateRunRecord | FiveRoleRunRecord, action: RawAndStateTrace | FiveRoleTrace, history: EvidenceStateHistory | None,
    receipts: dict[str, StateCommitReceipt] | None,
) -> None:
    events = [event for event in action.events if isinstance(event.details.operation, StateOperation)]
    if history is None:
        if events:
            raise ExportIntegrityError("B1 cannot contain State transition actions")
        return
    state = history.initial_state
    accepted = 0
    position = 0
    source_versions = {t.delta.to_state_version for t in history.verified_dt_contexts} | {
        t.delta.to_state_version for t in history.verified_sop_evaluations
    }
    while position < len(events):
        while accepted < len(history.accepted_deltas) and (
            history.accepted_deltas[accepted].to_state_version in source_versions
        ):
            state = apply_state_delta(state, history.accepted_deltas[accepted])
            accepted += 1
        start = events[position]
        if (
            not isinstance(start, StartedEvent)
            or not isinstance(start.details.operation, StateOperation)
            or start.actor != ComponentActor(kind="component", component_id=STATE_BUILDER_ID)
            or start.basis != StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=bind_incident_state(state))
            or start.details.source_links
            or start.parent_action_id is not None
            or start.retry_of_action_id is not None
            or start.details.operation.operation not in ("evaluate_delta", "commit_delta")
        ):
            raise ExportIntegrityError("State action differs from automatic B2 transition scope")
        # These automatic transitions finish before the next action can start.
        finish = events[position + 1] if position + 1 < len(events) else None
        if finish is not None and (
            not isinstance(finish, FinishedEvent) or finish.action_id != start.action_id
            or finish.sequence != start.sequence + 1
        ):
            raise ExportIntegrityError("automatic State actions must be sequential")
        candidate = history.accepted_deltas[accepted] if accepted < len(
            history.accepted_deltas
        ) else None
        matches = candidate is not None and start.details.operation.delta == DeltaRef(
            schema_id=candidate.schema_id,
            delta_id=candidate.delta_id, change_rule=candidate.change_rule,
        )
        if finish is not None and finish.details.status == TRACE_ACTION_SUCCEEDED:
            if not matches or candidate is None:
                raise ExportIntegrityError("successful State action has no matching accepted delta")
            after = apply_state_delta(state, candidate)
            commitment: NotCommitted | ReceiptClaim = NotCommitted(status="not-committed")
            if start.details.operation.operation == "commit_delta":
                result = finish.details.result
                if not isinstance(result, StateResult) or not isinstance(
                    result.commitment, ReceiptClaim
                ):
                    raise ExportIntegrityError("committed State action requires a receipt claim")
                commitment = result.commitment
                expected = StateCommitReceipt(
                    commitment.receipt_id, bind_incident_state(state),
                    bind_incident_state(after), candidate,
                )
                if receipts is None or receipts.get(commitment.receipt_id) != expected:
                    raise ExportIntegrityError("State action receipt differs from independent storage history")
            if finish.details.result != StateResult(
                kind="state_transition", observation="available", after=bind_incident_state(after),
                commitment=commitment,
            ):
                raise ExportIntegrityError("State action result differs from saved replay")
            state = after
            accepted += 1
        else:
            if (
                position + (1 if finish is None else 2) != len(events)
                or record.failure_class not in ("scenario_failed", RUN_FAILURE_CANCELLED)
                or (record.failure_class == "scenario_failed" and (
                    record.failure_details is None
                    or record.failure_details.get("scenario_failure_class") != "ingestion_error"
                ))
                or any(isinstance(e.details.operation, LlmOperation) for e in action.events)
            ):
                raise ExportIntegrityError("the recorded state change cannot fail before the model call")
            if finish is not None and not isinstance(finish.details.result, UnavailableResult):
                raise ExportIntegrityError("failed State evaluation cannot claim an accepted result")
            if finish is not None and (
                (finish.details.status == TRACE_ACTION_CANCELLED) != (record.failure_class == RUN_FAILURE_CANCELLED)
                or finish.details.status not in (TRACE_ACTION_CANCELLED, TRACE_ACTION_REJECTED, TRACE_ACTION_ERROR)
            ):
                raise ExportIntegrityError("State failure differs from the saved attempt outcome")
            if finish is None and matches and candidate is not None:
                # The transition may succeed before finish recording fails. The State
                # log, not a fabricated finish, keeps that actual mutation.
                state = apply_state_delta(state, candidate)
                accepted += 1
        position += 1 if finish is None else 2
    while accepted < len(history.accepted_deltas) and (
        history.accepted_deltas[accepted].to_state_version in source_versions
    ):
        state = apply_state_delta(state, history.accepted_deltas[accepted])
        accepted += 1
    if accepted != len(history.accepted_deltas) or bind_incident_state(state) != history.final_binding:
        raise ExportIntegrityError("The trace actions do not match the saved state changes.")
    inference_events = [e for e in action.events if isinstance(e.details.operation, LlmOperation)]
    if events and inference_events and inference_events[0].sequence <= events[-1].sequence:
        raise ExportIntegrityError("inference must follow automatic State transitions")


def _check_actions(
    record: RawAndStateRunRecord, execution: TraceRecord, action: object, history: EvidenceStateHistory | None,
    receipts: dict[str, StateCommitReceipt] | None,
    acceptance: FullAttemptAcceptance | None = None,
) -> None:

    if not isinstance(action, RawAndStateTrace):
        raise ExportIntegrityError("invalid action trace")
    _check_state_actions(record, action, history, receipts)
    events = [e for e in action.events if isinstance(e.details.operation, LlmOperation)]
    starts = [event for event in events if isinstance(event, StartedEvent)]
    finishes = [event for event in events if isinstance(event, FinishedEvent)]
    if (
        len(starts) > 1
        or len(finishes) > 1
        or any(not isinstance(e.details.operation, LlmOperation | StateOperation)
               and not (acceptance is not None and isinstance(e.details.operation, ValidationOperation | VerificationOperation))
               for e in action.events)
    ):
        raise ExportIntegrityError("action trace differs from the current single-agent execution")
    request = execution.reasoning_input
    if request is None:
        if events:
            raise ExportIntegrityError("action trace has no actual request")
        return
    if execution.calls and not starts:
        raise ExportIntegrityError("actual inference has no traced start")
    if record.execution_status == RUN_COMPLETED and (
        len(finishes) != 1 or action.trace_status != "sealed"
    ):
        raise ExportIntegrityError("each action needs an end record before the run can be marked complete")
    for start in starts:
        expected_actor = AgentActor(
            kind="agent", agent_id=record.configuration.lower() + "-single-agent", role=None
        )
        if start.actor != expected_actor or start.details.source_links:
            raise ExportIntegrityError("action actor/source scope mismatch")
        if isinstance(start.basis, StateBasis):
            if start.basis.state != record.final_state:
                raise ExportIntegrityError(
                    "action State basis differs from the saved final State"
                )
        elif record.configuration == B2:
            raise ExportIntegrityError("B2 inference requires a State basis")
        scope = InferenceTraceScope(
            actor=start.actor,
            basis=start.basis,
            request_input=AvailableInput(
                status="available",
                reference=InputRef(
                    input_id=request.call_id,
                    representation="inference_request",
                ),
            ),
            parent_action_id=None,
            retry_of_action_id=None,
        )
        if not isinstance(start.basis, StateBasis) and start.basis.input != scope.request_input:
            raise ExportIntegrityError("raw evidence basis differs from the saved request")
        observation = _request_observation(request, scope)
        if start.details.operation != LlmOperation(kind="llm_call", request=observation):
            raise ExportIntegrityError(
                "action request metadata differs from the actual inference input"
            )
        for finish in finishes:
            if not execution.calls:
                expected_failure = (
                    (TRACE_ACTION_CANCELLED, TRACE_CANCELLED_REASON)
                    if record.failure_class == RUN_FAILURE_CANCELLED
                    else ("error", "operation-error")
                )
                if (
                    record.failure_class not in ("runner_error", RUN_FAILURE_CANCELLED)
                    or not isinstance(finish.details.result, UnavailableResult)
                    or (finish.details.status, finish.details.result.reason) != expected_failure
                ):
                    raise ExportIntegrityError("action outcome has no saved inference result")
            else:
                expected = _observation(execution.calls[0], request, observation)
                cancelled = (
                    isinstance(finish.details.result, UnavailableResult)
                    and finish.details.result.reason == TRACE_CANCELLED_REASON
                    and finish.details.status == TRACE_ACTION_CANCELLED
                    and execution.calls[0].status == CALL_CANCELLED
                )
                if not cancelled and (
                    finish.details.result != expected.result
                    or finish.details.status != expected.status
                ):
                    raise ExportIntegrityError("action outcome differs from observed inference")


def _check_retry_parent(
    parent: str | None, chain: list[PairedRunAttempt], config: RawAndStateRunSettings
) -> None:
    if not chain:
        if parent is not None:
            raise ExportIntegrityError("retry has no committed parent")
        return
    tip = chain[-1].record
    policy = config.common_factors.inference.retry
    if (
        parent != tip.run_id
        or tip.failure_class not in policy.retry_on
        or len(chain) >= policy.max_attempts
    ):
        raise ExportIntegrityError(
            "attempt would repeat a completed/exhausted cell or fork retry lineage"
        )


def _check_lineage(
    attempt: PairedRunAttempt, config: RawAndStateRunSettings, chain: list[PairedRunAttempt]
) -> None:
    _check_retry_parent(attempt.record.retry_of_run_id, chain, config)
    if chain and datetime.fromisoformat(attempt.record.started_at) < datetime.fromisoformat(
        chain[-1].record.finished_at
    ):
        raise ExportIntegrityError("retry starts before its parent finishes")


def _accepted_outcome(outcome: object) -> bool:
    if not isinstance(outcome, dict):
        return False
    result = outcome.get("result")
    return isinstance(result, dict) and result.get("status") in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE)
