"""Save and read B1 archives with the source used for each case.

Saved sources prove input/hash consistency, not authenticated run records or
controlled comparability. Missing execution observations remain unverified.
"""

from datetime import datetime
from pathlib import Path
from typing import cast

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EvidenceRunRecord,
    EvidenceRunSettings,
    dump_evidence_run_record,
    dump_evidence_run_settings,
    load_evidence_run_record_json,
    load_evidence_run_settings_json,
    parse_evidence_run_record,
)
from incident_platform.experiments.inputs.input_hashes import (
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.runs.evidence_batch import PlannedInstance, _config_id
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    _copy_checked_evidence_plan,
    build_evidence_run_settings,
)
from incident_platform.experiments.runs.run_evidence_cases import (
    CheckedEvidenceAttempt,
    _planned_source,
)
from incident_platform.experiments.runs.run_from_evidence import b1_user_message
from incident_platform.experiments.storage.batch_export import (
    ExportIntegrityError,
    _Config,
    _config_path,
    _json_bytes,
    _Record,
    _run_record_path,
    _verify_batch_export,
    _write_batch_export,
)
from incident_platform.experiments.storage.run_records import (
    EvidenceRunManifest,
    TraceRecord,
    load_trace_record_json,
)
from incident_platform.ingestion.service import record_from_submission
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_json, parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import (
    REPLAY_COMPLETED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    ReplayConfig,
    build_submissions,
)

EVIDENCE_RESULT_KIND = "single-agent-evidence-run"


def _source_path(config_id: str) -> str:
    return f"sources/{config_id}.json"


def _config_bytes(config: _Config) -> bytes:
    if not isinstance(config, EvidenceRunSettings):
        raise ExportIntegrityError("the export needs settings in the format used by these runs")
    return _json_bytes(dump_evidence_run_settings(config))


def _record_bytes(record: _Record) -> bytes:
    if not isinstance(record, EvidenceRunRecord):
        raise ExportIntegrityError("this export needs attempts recorded with the expected run format")
    return _json_bytes(dump_evidence_run_record(record))


def _checked_source(source: ScenarioDefinition) -> ScenarioDefinition:
    return parse_scenario(copy_model_fields(source, SCENARIO_SCHEMA_ID, ScenarioDefinition))


def save_evidence_results(
    directory: Path,
    *,
    plan: EvidenceRunPlan,
    catalog: ValidatedCatalog,
    export_id: str,
    created_at: UtcTimestamp,
    attempts: tuple[CheckedEvidenceAttempt, ...],
    missing_reason: str = "not executed in this batch",
) -> EvidenceRunManifest:
    checked_plan = _copy_checked_evidence_plan(plan)
    configs = build_evidence_run_settings(checked_plan, catalog)
    sources = {c.config_id: _planned_source(c, catalog).scenario for c in configs}
    by_id = {c.config_id: c for c in configs}
    checked_attempts: list[CheckedEvidenceAttempt] = []
    for attempt in attempts:
        record = parse_evidence_run_record(dump_evidence_run_record(attempt.record))
        if record.config_id not in by_id:
            raise ExportIntegrityError("attempt references an unplanned configuration")
        source = _checked_source(attempt.planned_scenario)
        expected = sources[record.config_id]
        if source.model_dump(mode="json", exclude_unset=True) != expected.model_dump(
            mode="json", exclude_unset=True
        ):
            raise ExportIntegrityError(
                "saved attempt source differs from the saved planned source"
            )
        checked_attempts.append(CheckedEvidenceAttempt(record, attempt.artifacts, source))
    extra = {
        _source_path(c.config_id): (
            _json_bytes(sources[c.config_id].model_dump(mode="json", exclude_unset=True)),
            load_scenario_json,
        )
        for c in configs
    }
    return _write_batch_export(
        directory,
        plan=checked_plan,
        export_id=export_id,
        created_at=created_at,
        configs=configs,
        attempts=tuple(checked_attempts),
        missing_reason=missing_reason,
        config_reader=load_evidence_run_settings_json,
        record_reader=load_evidence_run_record_json,
        config_bytes=_config_bytes,
        record_bytes=_record_bytes,
        extra_files=extra,
        verify=check_evidence_run_archive,
        final_kind=EVIDENCE_RESULT_KIND,
    )


def check_evidence_run_archive(directory: Path) -> EvidenceRunManifest:
    """Recompute saved sources; inspect actual origin/input only where recorded."""
    verified = _verify_batch_export(
        directory,
        config_reader=load_evidence_run_settings_json,
        record_reader=load_evidence_run_record_json,
        final_kind=EVIDENCE_RESULT_KIND,
    )
    configs = verified.configs
    records = cast(tuple[EvidenceRunRecord, ...], verified.records)
    content = verified.content
    allowed = {_config_path(c.config_id) for c in configs.values()}
    sources: dict[str, ScenarioDefinition] = {}
    revisions: dict[str, str] = {}
    common: object = None
    seeds: dict[int, object] = {}
    for config in configs.values():
        source_path = _source_path(config.config_id)
        if source_path not in content:
            raise ExportIntegrityError("The source index has no entry for this configuration.")
        source = load_scenario_json(content[source_path])
        # This checks saved input consistency/representability only. Actual origin
        # is compared separately below when execution saved that observation.
        verify_experiment_identities(
            config,
            source,
            replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin),
        )
        sources[config.config_id] = source
        allowed.add(source_path)
        previous = revisions.setdefault(
            config.scenario.scenario_id, config.scenario.scenario_input_id
        )
        if previous != config.scenario.scenario_input_id:
            raise ExportIntegrityError("The batch uses more than one input set for the same scenario.")
        planned = PlannedInstance(
            scenario_id=config.scenario.scenario_id,
            scenario_input_id=config.scenario.scenario_input_id,
            evidence_variant=config.scenario.evidence_variant,
        )
        if config.config_id != _config_id(planned, config.repetition_index):
            raise ExportIntegrityError("the settings ID does not match the planned case")
        current = (
            config.common_factors.model_dump(mode="json", exclude_unset=True),
            config.randomness.seed_policy,
            config.randomness.declared_seed_support,
        )
        if common is not None and current != common:
            raise ExportIntegrityError("The saved batch contains different settings for the same comparison.")
        common = current
        repetition_seed = seeds.setdefault(
            config.repetition_index, config.randomness.requested_seed
        )
        if repetition_seed != config.randomness.requested_seed:
            raise ExportIntegrityError("the planned seeds for repeated runs differ between cases")
    trace_ids: set[str] = set()
    for record in records:
        if record.trace_id in trace_ids:
            raise ExportIntegrityError("more than one attempt uses the same trace ID")
        trace_ids.add(record.trace_id)
        refs = record.artifact_refs
        allowed.update((_run_record_path(record.run_id), refs.trace))
        if refs.raw_output is not None:
            allowed.add(refs.raw_output)
        trace = load_trace_record_json(content[refs.trace])
        _check_execution(configs[record.config_id], record, trace, sources[record.config_id])
    if verified.manifest.result_refs or set(content) != allowed:
        raise ExportIntegrityError(
            "the archive must contain exactly the expected settings, sources and run attempts"
        )
    if len({path.casefold() for path in allowed}) != len(allowed):
        raise ExportIntegrityError("the archive uses file paths that differ only in letter case")
    return verified.manifest


def _check_execution(
    config: EvidenceRunSettings, record: EvidenceRunRecord, trace: TraceRecord, source: ScenarioDefinition
) -> None:
    info = trace.scenario_run
    if info.get("recorded") is False:
        if trace.reasoning_input is not None:
            raise ExportIntegrityError("inference input has no completed recorded scenario")
        return
    raw = info.get("scenario_run")
    if info.get("recorded") is not True or not isinstance(raw, dict):
        raise ExportIntegrityError("the attempt does not provide valid records of the scenario run")
    for name, expected in (
        ("run_id", record.run_id),
        ("scenario_id", source.scenario_id),
        ("scenario_input_id", source.scenario_input_id),
        ("scenario_instance_id", source.scenario_instance_id),
        ("evidence_variant", source.evidence_variant),
    ):
        if raw.get(name) != expected:
            raise ExportIntegrityError(
                "recorded scenario identities differ from the saved source"
            )
    origin = raw.get("run_origin")
    if not isinstance(origin, str):
        raise ExportIntegrityError("recorded scenario has no actual replay origin")
    try:
        verify_replay_origin(config.common_factors.replay, source, datetime.fromisoformat(origin))
    except (ValueError, ArtifactRejectedError) as exc:
        raise ExportIntegrityError("recorded replay origin differs from the checked origin") from exc
    outcomes = raw.get("outcomes")
    if (
        type(raw.get("planned_event_count")) is not int
        or raw.get("planned_event_count") != len(source.events)
        or not isinstance(outcomes, list)
        or len(outcomes) > len(source.events)
    ):
        raise ExportIntegrityError(
            "The saved scenario has a different event count from the plan."
        )
    for outcome, event in zip(outcomes, source.events):
        if (
            not isinstance(outcome, dict)
            or outcome.get("event_id") != event.event_id
            or type(outcome.get("sequence")) is not int
            or outcome.get("sequence") != event.sequence
        ):
            raise ExportIntegrityError("recorded deliveries differ from the planned event prefix")
    request = trace.reasoning_input
    if request is None:
        return
    if raw.get("execution_status") != REPLAY_COMPLETED or len(outcomes) != len(source.events):
        raise ExportIntegrityError("B1 inference cannot consume a partial planned scenario")
    for outcome in outcomes:
        result = outcome.get("result") if isinstance(outcome, dict) else None
        if not isinstance(result, dict) or result.get("status") not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
            raise ExportIntegrityError("B1 inference cannot follow a rejected delivery")
    evidence: dict[str, EvidenceWithSource] = {}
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
    for submission in build_submissions(
        loaded, ReplayConfig(datetime.fromisoformat(origin), "unpaced"), record.run_id
    ):
        candidate = record_from_submission(submission)
        evidence.setdefault(candidate.evidence_id, candidate)
    expected_input = b1_user_message(record.run_id, record.incident_id, tuple(evidence.values()))
    if request.messages[1].content != expected_input:
        raise ExportIntegrityError(
            "B1 reasoning input differs from the full planned source and actual origin"
        )
