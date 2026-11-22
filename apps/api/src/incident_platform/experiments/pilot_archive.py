"""Exact v2 B1 archives using unchanged manifest1 and completion-only trace1.

Retained sources prove input/hash consistency, not authenticated runtime capture or
controlled comparability. Missing execution observations remain unverified.
"""

from datetime import datetime
from pathlib import Path
from typing import cast

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceRecordV2
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.b1 import b1_user_message
from incident_platform.experiments.batch import PlannedInstance, _config_id
from incident_platform.experiments.export import (
    ExportIntegrityError,
    _Config,
    _config_path,
    _json_bytes,
    _Record,
    _run_record_path,
    _verify_batch_export,
    _write_batch_export,
)
from incident_platform.experiments.identities import (
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.pilot_batch import (
    PilotBatchPlanV2,
    _plan_snapshot,
    plan_configs_v2,
)
from incident_platform.experiments.pilot_records import (
    ExperimentConfigV2,
    RunRecordV2,
    dump_experiment_config_v2,
    dump_run_record_v2,
    load_experiment_config_v2_json,
    load_run_record_v2_json,
    parse_run_record_v2,
)
from incident_platform.experiments.pilot_runner import AttemptResultV2, _planned_source
from incident_platform.experiments.records import (
    ExportManifest,
    TraceRecord,
    load_trace_record_json,
)
from incident_platform.ingestion.service import record_from_submission
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.loader import load_scenario_json, parse_scenario
from incident_platform.scenario.model import SCENARIO_SCHEMA_ID, ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions


def _source_path(config_id: str) -> str:
    return f"sources/{config_id}.json"


def _config_bytes(config: _Config) -> bytes:
    if not isinstance(config, ExperimentConfigV2):
        raise ExportIntegrityError("v2 export requires exact v2 configurations")
    return _json_bytes(dump_experiment_config_v2(config))


def _record_bytes(record: _Record) -> bytes:
    if not isinstance(record, RunRecordV2):
        raise ExportIntegrityError("v2 export requires fresh exact v2 attempts")
    return _json_bytes(dump_run_record_v2(record))


def _checked_source(source: ScenarioDefinition) -> ScenarioDefinition:
    return parse_scenario(detached_model(source, SCENARIO_SCHEMA_ID, ScenarioDefinition))


def write_batch_export_v2(
    directory: Path,
    *,
    plan: PilotBatchPlanV2,
    catalog: ValidatedCatalog,
    export_id: str,
    created_at: UtcTimestamp,
    attempts: tuple[AttemptResultV2, ...],
    missing_reason: str = "not executed in this batch",
) -> ExportManifest:
    checked_plan = _plan_snapshot(plan)
    configs = plan_configs_v2(checked_plan, catalog)
    sources = {c.config_id: _planned_source(c, catalog).scenario for c in configs}
    by_id = {c.config_id: c for c in configs}
    checked_attempts: list[AttemptResultV2] = []
    for attempt in attempts:
        record = parse_run_record_v2(dump_run_record_v2(attempt.record))
        if record.config_id not in by_id:
            raise ExportIntegrityError("attempt references an unplanned configuration")
        source = _checked_source(attempt.planned_scenario)
        expected = sources[record.config_id]
        if source.model_dump(mode="json", exclude_unset=True) != expected.model_dump(
            mode="json", exclude_unset=True
        ):
            raise ExportIntegrityError(
                "retained attempt source differs from the frozen planned source"
            )
        checked_attempts.append(AttemptResultV2(record, attempt.artifacts, source))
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
        config_reader=load_experiment_config_v2_json,
        record_reader=load_run_record_v2_json,
        config_bytes=_config_bytes,
        record_bytes=_record_bytes,
        extra_files=extra,
        verify=verify_batch_export_v2,
    )


def verify_batch_export_v2(directory: Path) -> ExportManifest:
    """Recompute retained sources; inspect actual origin/input only where recorded."""
    verified = _verify_batch_export(
        directory,
        config_reader=load_experiment_config_v2_json,
        record_reader=load_run_record_v2_json,
    )
    configs = cast(dict[str, ExperimentConfigV2], verified.configs)
    records = cast(tuple[RunRecordV2, ...], verified.records)
    content = verified.content
    allowed = {_config_path(c.config_id) for c in configs.values()}
    sources: dict[str, ScenarioDefinition] = {}
    revisions: dict[str, str] = {}
    common: object = None
    seeds: dict[int, object] = {}
    for config in configs.values():
        source_path = _source_path(config.config_id)
        if source_path not in content:
            raise ExportIntegrityError("v2 configuration has no indexed retained source")
        source = load_scenario_json(content[source_path])
        # This checks frozen input consistency/representability only. Actual origin
        # is compared separately below when execution retained that observation.
        verify_experiment_identities(
            config,
            source,
            replay_origin=datetime.fromisoformat(config.common_factors.replay.replay_origin),
        )
        sources[config.config_id] = source
        allowed.add(source_path)
        previous = revisions.setdefault(
            config.scenario.scenario_id, config.scenario.scenario_version
        )
        if previous != config.scenario.scenario_version:
            raise ExportIntegrityError("one v2 batch selects several revisions of a scenario base")
        planned = PlannedInstance(
            scenario_id=config.scenario.scenario_id,
            scenario_version=config.scenario.scenario_version,
            evidence_variant=config.scenario.evidence_variant,
        )
        if config.config_id != _config_id(planned, config.repetition_index):
            raise ExportIntegrityError("v2 config ID differs from its planned cell")
        current = (
            config.common_factors.model_dump(mode="json", exclude_unset=True),
            config.randomness.seed_policy,
            config.randomness.declared_seed_support,
        )
        if common is not None and current != common:
            raise ExportIntegrityError("v2 shared factor values differ within the frozen batch")
        common = current
        repetition_seed = seeds.setdefault(
            config.repetition_index, config.randomness.requested_seed
        )
        if repetition_seed != config.randomness.requested_seed:
            raise ExportIntegrityError("v2 repetition seed schedule differs across instances")
    trace_ids: set[str] = set()
    for record in records:
        if record.trace_id in trace_ids:
            raise ExportIntegrityError("v2 attempts share a reserved trace identity")
        trace_ids.add(record.trace_id)
        refs = record.artifact_refs
        allowed.update((_run_record_path(record.run_id), refs.trace))
        if refs.raw_output is not None:
            allowed.add(refs.raw_output)
        trace = load_trace_record_json(content[refs.trace])
        _check_execution(configs[record.config_id], record, trace, sources[record.config_id])
    if verified.manifest.result_refs or set(content) != allowed:
        raise ExportIntegrityError(
            "v2 archive files must be exactly its configs, sources and attempts"
        )
    if len({path.casefold() for path in allowed}) != len(allowed):
        raise ExportIntegrityError("v2 archive paths collide by letter case")
    return verified.manifest


def _check_execution(
    config: ExperimentConfigV2, record: RunRecordV2, trace: TraceRecord, source: ScenarioDefinition
) -> None:
    info = trace.scenario_run
    if info.get("recorded") is False:
        if trace.reasoning_input is not None:
            raise ExportIntegrityError("inference input has no completed recorded scenario")
        return
    raw = info.get("scenario_run")
    if info.get("recorded") is not True or not isinstance(raw, dict):
        raise ExportIntegrityError("v2 attempt has invalid scenario execution evidence")
    for name, expected in (
        ("run_id", record.run_id),
        ("scenario_id", source.scenario_id),
        ("scenario_version", source.scenario_version),
        ("scenario_instance_id", source.scenario_instance_id),
        ("evidence_variant", source.evidence_variant),
    ):
        if raw.get(name) != expected:
            raise ExportIntegrityError(
                "recorded scenario identities differ from the retained source"
            )
    origin = raw.get("run_origin")
    if not isinstance(origin, str):
        raise ExportIntegrityError("recorded scenario has no actual replay origin")
    try:
        verify_replay_origin(config.common_factors.replay, source, datetime.fromisoformat(origin))
    except (ValueError, ArtifactRejectedError) as exc:
        raise ExportIntegrityError("recorded replay origin differs from the frozen origin") from exc
    outcomes = raw.get("outcomes")
    if (
        type(raw.get("planned_event_count")) is not int
        or raw.get("planned_event_count") != len(source.events)
        or not isinstance(outcomes, list)
        or len(outcomes) > len(source.events)
    ):
        raise ExportIntegrityError(
            "recorded scenario does not retain the complete planned event count"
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
    if raw.get("execution_status") != "completed" or len(outcomes) != len(source.events):
        raise ExportIntegrityError("B1 inference cannot consume a partial planned scenario")
    for outcome in outcomes:
        result = outcome.get("result") if isinstance(outcome, dict) else None
        if not isinstance(result, dict) or result.get("status") not in ("accepted", "duplicate"):
            raise ExportIntegrityError("B1 inference cannot follow a rejected delivery")
    evidence: dict[str, EvidenceRecordV2] = {}
    loaded = LoadedScenario(
        ScenarioRunContext(
            source.scenario_id,
            source.scenario_version,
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
