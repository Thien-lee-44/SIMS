"""Save each checked attempt and open it without starting another run."""

import stat
from collections import defaultdict
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.settings import (
    SELECTED_B4_RUN,
    ObservedNativeConfig,
    ObservedNativePlan,
    SelectedB4Run,
)
from incident_platform.experiments.runs.call_history import ModelCallRecord
from incident_platform.experiments.storage.archive import (
    ObservedNativeAttempt,
    SavedComparisonAttempt,
    SelectedB4AttemptPayload,
    _inventory,
    _wire,
    observed_usage,
)
from incident_platform.experiments.storage.batch_checkpoints import (
    attempt_payload,
    selected_b4_attempt_payload,
)
from incident_platform.experiments.storage.publish_files import (
    ExportIntegrityError,
    _read_file,
    check_archive_entry,
    load_final_result,
    save_final_result,
)
from incident_platform.experiments.storage.run_records import path_safe_id

_SELECTION = "selection.json"
_ATTEMPT = "attempt.json"
_SELECTION_KIND = "campaign-selection"
_ATTEMPT_KIND = "campaign-attempt"
_SELECTION_IDS = TypeAdapter(tuple[StableId, ...])


def _read_saved(path: Path, kind: str, entry: str) -> object:
    record = load_final_result(path, expected_kind=kind, expected_entry=entry)
    if record is None or set(record.files) != {entry}:
        raise ExportIntegrityError("The run record must include the saved file and its checksum.")
    raw = _read_file(path / entry, lambda stream: stream.read())
    if hash_bytes(raw) != record.files[entry]:
        raise ExportIntegrityError("The run record changed during inspection.")
    return strict_json_loads(raw)


def start_campaign(results: Path, configs: tuple[ObservedNativeConfig, ...]) -> None:
    # Claim the directory before starting any model requests.
    results.mkdir(mode=0o700)
    save_final_result(
        results / "selection", {_SELECTION: write_stable_json([item.config_id for item in configs])},
        lambda path: None, kind=_SELECTION_KIND, entry=_SELECTION,
    )


def save_case_attempt(results: Path, attempt: ObservedNativeAttempt) -> None:
    record = attempt.record
    payload = (selected_b4_attempt_payload(attempt) if isinstance(record, SelectedB4Run)
               else attempt_payload(attempt))
    case_directory = results / path_safe_id(record.config_id)
    case_directory.mkdir(mode=0o700, exist_ok=True)
    if not stat.S_ISDIR(check_archive_entry(case_directory)):
        raise ExportIntegrityError("The case results must use a directory.")
    directory = case_directory / path_safe_id(record.run_id)
    save_final_result(
        directory, {_ATTEMPT: _wire(payload)},
        lambda path: None, kind=_ATTEMPT_KIND, entry=_ATTEMPT,
    )


def attempt_measurements(attempt: ObservedNativeAttempt) -> dict[str, object]:
    """Report measurements from checked call records, including missing values."""
    calls_by_role: defaultdict[str | None, list[ModelCallRecord]] = defaultdict(list)
    for call in attempt.calls:
        calls_by_role[call.request.context.role].append(call)
    return {
        "duration_ms": attempt.record.duration_ms,
        "usage": attempt.record.usage.model_dump(mode="json"),
        "source_reads": len(attempt.source_receipts),
        "model_calls_by_role": [
            {
                "role": role,
                "recorded_calls": len(calls),
                "calls_without_result": sum(call.result is None for call in calls),
                "call_duration_ms": [
                    call.result.timing.duration_ms if call.result is not None else None
                    for call in calls
                ],
                "usage": observed_usage(tuple(calls), ()).model_dump(
                    mode="json", include={"llm_calls", "input_tokens", "output_tokens", "provider_latency_ms"},
                ),
            }
            for role, calls in calls_by_role.items()
        ],
    }


def read_campaign_attempts(
    results: Path, plans: tuple[ObservedNativePlan, ...],
) -> tuple[tuple[str, ...], tuple[ObservedNativeAttempt, ...]]:
    if not stat.S_ISDIR(check_archive_entry(results)):
        raise ExportIntegrityError("Choose the directory with the saved campaign results.")
    selected = _SELECTION_IDS.validate_python(_read_saved(results / "selection", _SELECTION_KIND, _SELECTION), strict=False)
    known = {config.config_id: config for plan in plans for config in plan.configs}
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= known.keys():
        raise ExportIntegrityError("The saved selection does not match the run plans.")
    for entry in results.iterdir():
        if entry.name in {*selected, "selection"} and stat.S_ISDIR(check_archive_entry(entry)):
            continue
        raise ExportIntegrityError("The results folder contains a file outside the saved selection.")
    attempts = []
    for config_id in selected:
        directory = results / path_safe_id(config_id)
        if not directory.exists():
            continue
        by_previous: dict[str | None, ObservedNativeAttempt] = {}
        for path in directory.iterdir():
            # A process may have stopped before moving a saved result into place.
            if path.name.startswith(".") and ".partial-" in path.name:
                continue
            raw = _read_saved(path, _ATTEMPT_KIND, _ATTEMPT)
            if not isinstance(raw, dict):
                raise ExportIntegrityError("The saved attempt must be a JSON object.")
            selected_b4 = (isinstance(raw.get("record"), dict)
                           and raw["record"].get("schema_id") == SELECTED_B4_RUN)
            model = SelectedB4AttemptPayload if selected_b4 else SavedComparisonAttempt
            attempt = model.model_validate(raw).restored()
            record = attempt.record
            if (record.config_id != config_id or record.run_id != path.name
                    or record.retry_of_run_id in by_previous):
                raise ExportIntegrityError("A saved attempt does not match its case, run or earlier attempt.")
            by_previous[record.retry_of_run_id] = attempt
        previous = None
        while previous in by_previous:
            attempt = by_previous.pop(previous)
            attempts.append(attempt)
            previous = attempt.record.run_id
        if by_previous:
            raise ExportIntegrityError("A retry is missing its earlier saved attempt.")
    for plan in plans:
        _inventory(plan, tuple(item for item in attempts if item.record.dt_condition == plan.configs[0].dt_condition), None)
    return selected, tuple(attempts)
