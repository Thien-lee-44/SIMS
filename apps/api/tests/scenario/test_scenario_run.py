"""Check case loading, event order and the data sent to a run."""

import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, REPORTS_WITH_COPIES, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import SeedCatalogError, load_seed_catalog
from incident_platform.scenario.model import BASE_REPORTS, EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.run import (
    LoadedScenario,
    ScenarioRequestError,
    ScenarioRunContext,
    load_scenario_run,
    select_scenario_run,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

REPO_SCENARIOS = Path(__file__).resolve().parents[4] / "scenarios"
SEEDS = {
    SMOKE_IN_ROOM: "fire/smoke_in_room/sensor_and_staff_reports.json",
    AIR_HANDLER_FAN_FAULT: "equipment/air_handler_fan_fault/sensor_and_staff_reports.json",
}
CELLS = [(scenario_id, condition) for scenario_id in SEEDS for condition in EVIDENCE_VARIANTS]
CASE_TESTS = [
    pytest.param(scenario_id, condition,
                 id=f"{Path(SEEDS[scenario_id]).parent.name}-{condition.replace('_', '-')}")
    for scenario_id, condition in CELLS
]


def run_until_first_event(
    root: Path, scenario_id: str, version: str, condition: str
) -> list[EvidenceInjectionEvent]:
    """What a runner does: load first, then deliver events in order."""
    delivered: list[EvidenceInjectionEvent] = []
    loaded = load_scenario_run(root, scenario_id, version, condition)
    delivered.extend(loaded.events)
    return delivered


def copy_seeds(tmp_path: Path) -> Path:
    root = tmp_path / "scenarios"
    for seed in load_seed_catalog(REPO_SCENARIOS):
        target = root / seed.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_SCENARIOS / seed.path, target)
    return root


# --- valid runs ----------------------------------------------------------------------


@pytest.mark.parametrize(("scenario_id", "condition"), CASE_TESTS)
def test_loaded_scenario_keeps_details_and_event_order(
    scenario_id: str, condition: EvidenceVariant
) -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "sensor_and_staff_reports", condition)
    assert loaded.context == ScenarioRunContext(
        scenario_id=scenario_id,
        scenario_input_id="sensor_and_staff_reports",
        scenario_instance_id=f"{scenario_id}.{condition}",
        evidence_variant=condition,
        source_path=SEEDS[scenario_id],
    )
    [seed] = [s for s in load_seed_catalog(REPO_SCENARIOS) if s.path == SEEDS[scenario_id]]
    assert loaded.events == generate_variant(seed.base, condition).instance.events
    events = loaded.events
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    offsets = [e.received_offset_ms for e in events]
    assert offsets == sorted(offsets)


def test_runner_input_contains_only_details_and_events() -> None:
    assert {f.name for f in dataclasses.fields(LoadedScenario)} == {"context", "events"}
    loaded = load_scenario_run(REPO_SCENARIOS, SMOKE_IN_ROOM, "sensor_and_staff_reports", "conflicting")
    text = json.dumps([e.model_dump(mode="json") for e in loaded.events])
    assert "conflicts_with" not in text and "unresolved" not in text


def test_loading_is_repeatable_and_immutable() -> None:
    first = load_scenario_run(REPO_SCENARIOS, AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports", "delayed")
    second = load_scenario_run(REPO_SCENARIOS, AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports", "delayed")
    assert first == second
    assert isinstance(first.events, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.context.scenario_input_id = REPORTS_WITH_COPIES


# --- invalid requests and files stop the run before any event -----------------------


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", "irrelevant", "UNKNOWN_EVIDENCE_VARIANT",
                     id="split-condition-name"),
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", "Clean", "UNKNOWN_EVIDENCE_VARIANT",
                     id="condition-case"),
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", "", "UNKNOWN_EVIDENCE_VARIANT",
                     id="condition-empty"),
        pytest.param("fire-smoke-room-99", "sensor_and_staff_reports", "clean", "SCENARIO_NOT_FOUND", id="unknown-id"),
        pytest.param("Fire-Smoke-Room-01", "sensor_and_staff_reports", "clean", "SCENARIO_NOT_FOUND", id="id-case"),
        pytest.param(SMOKE_IN_ROOM, "missing_report_set", "clean", "SCENARIO_NOT_FOUND",
                     id="unknown-version"),
        pytest.param(SMOKE_IN_ROOM, "latest", "clean", "SCENARIO_NOT_FOUND",
                     id="no-latest-alias"),
        pytest.param(SMOKE_IN_ROOM, "", "clean", "SCENARIO_NOT_FOUND",
                     id="version-required"),
        pytest.param(SMOKE_IN_ROOM, "SENSOR_AND_STAFF_REPORTS", "clean", "SCENARIO_NOT_FOUND",
                     id="version-case"),
        pytest.param(SMOKE_IN_ROOM, " sensor_and_staff_reports", "clean", "SCENARIO_NOT_FOUND",
                     id="version-not-trimmed"),
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", None, "UNKNOWN_EVIDENCE_VARIANT",
                     id="condition-null-from-config"),
    ],
)
def test_bad_request_delivers_nothing(
    scenario_id: str, version: str, condition: str, code: str
) -> None:
    delivered: list[EvidenceInjectionEvent] = []
    with pytest.raises(ScenarioRequestError) as caught:
        delivered = run_until_first_event(REPO_SCENARIOS, scenario_id, version, condition)
    assert caught.value.code == code
    assert delivered == []


def test_not_found_lists_available_input_ids() -> None:
    with pytest.raises(ScenarioRequestError) as caught:
        load_scenario_run(REPO_SCENARIOS, SMOKE_IN_ROOM, "missing_report_set", BASE_REPORTS)
    assert caught.value.to_dict() == {
        "code": "SCENARIO_NOT_FOUND",
        "detail": {
            "scenario_id": SMOKE_IN_ROOM,
            "scenario_input_id": "missing_report_set",
            "available_input_ids": [REPORTS_WITH_COPIES, "sensor_and_staff_reports"],
        },
    }


def _break(root: Path, relative: str, text: str) -> None:
    (root / relative).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("relative", "text"),
    [
        pytest.param(SEEDS[SMOKE_IN_ROOM], "{", id="requested-file-malformed"),
        pytest.param(SEEDS[AIR_HANDLER_FAN_FAULT], "{", id="other-file-malformed"),
        pytest.param("fire/notes.txt", "draft", id="stray-file"),
    ],
)
def test_invalid_catalog_delivers_nothing(tmp_path: Path, relative: str, text: str) -> None:
    root = copy_seeds(tmp_path)
    _break(root, relative, text)
    delivered: list[EvidenceInjectionEvent] = []
    with pytest.raises(SeedCatalogError):
        delivered = run_until_first_event(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", "clean")
    assert delivered == []


def test_invalid_content_in_requested_seed_delivers_nothing(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    path = root / SEEDS[SMOKE_IN_ROOM]
    document = json.loads(path.read_text(encoding="utf-8"))
    document["events"][1]["received_offset_ms"] = 1  # earlier than event 1: misordered
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SeedCatalogError) as caught:
        run_until_first_event(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", "clean")
    [problem] = caught.value.problems
    assert problem.code == "INVALID_ARTIFACT"
    assert problem.detail["violations"][0]["code"] == "EVENTS_OUT_OF_ORDER"


def _edit_fire(root: Path, change: Callable[[dict[str, Any]], None]) -> None:
    path = root / SEEDS[SMOKE_IN_ROOM]
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        pytest.param(lambda d: d.update(schema_version="unexpected_format"), "extra_forbidden",
                     id="old field"),
        pytest.param(lambda d: d.update(schema_id="scenario_definition"), "UNKNOWN_SCHEMA_ID",
                     id="hand-written-instance-not-loadable"),
    ],
)
def test_only_supported_scenario_base_files_load(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], code: str
) -> None:
    root = copy_seeds(tmp_path)
    _edit_fire(root, change)
    delivered: list[EvidenceInjectionEvent] = []
    with pytest.raises(SeedCatalogError) as caught:
        delivered = run_until_first_event(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", "clean")
    [problem] = caught.value.problems
    assert problem.code == "INVALID_ARTIFACT"
    if code == "extra_forbidden":
        assert [(issue["code"], issue["loc"]) for issue in problem.detail["violations"]] == [
            ("extra_forbidden", ["schema_version"]),
        ]
    else:
        assert problem.detail["code"] == code
    assert delivered == []


def test_scenario_loads_matching_content_for_each_input_set(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    later_case_file = root / "fire/smoke_in_room/reports_with_copies.json"
    document = json.loads((root / SEEDS[SMOKE_IN_ROOM]).read_text(encoding="utf-8"))
    document["scenario_input_id"] = REPORTS_WITH_COPIES
    document["events"][3]["received_offset_ms"] = 125000
    later_case_file.write_text(json.dumps(document), encoding="utf-8")

    earlier_case_run = load_scenario_run(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)
    later_case_run = load_scenario_run(root, SMOKE_IN_ROOM, REPORTS_WITH_COPIES, BASE_REPORTS)
    assert (earlier_case_run.context.scenario_input_id, earlier_case_run.events[3].received_offset_ms) == ("sensor_and_staff_reports", 120000)
    assert (later_case_run.context.scenario_input_id, later_case_run.events[3].received_offset_ms) == (REPORTS_WITH_COPIES, 125000)
    assert later_case_run.context.source_path == "fire/smoke_in_room/reports_with_copies.json"
    with pytest.raises(ScenarioRequestError) as caught:
        load_scenario_run(root, SMOKE_IN_ROOM, "missing_report_set", BASE_REPORTS)
    assert caught.value.detail["available_input_ids"] == [REPORTS_WITH_COPIES, "sensor_and_staff_reports"]


def test_ties_in_a_loaded_stream_follow_the_tie_break_rule(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    # Re-delivery at the original's offset and an injection at an existing offset.
    _edit_fire(root, lambda d: d["variants"]["duplicate"]["redeliver"][0].update(after_ms=0))
    _edit_fire(root, lambda d: d["variants"]["conflicting"]["inject"][0].update(
        received_offset_ms=120000))
    duplicate = load_scenario_run(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", "duplicate").events
    assert [(e.event_id, e.received_offset_ms) for e in duplicate[:2]] == [
        ("deliver_room_smoke_alarm", 2000), ("deliver_room_smoke_alarm.repeat_1", 2000)
    ]
    conflicting = load_scenario_run(root, SMOKE_IN_ROOM, "sensor_and_staff_reports", "conflicting").events
    assert [(e.event_id, e.received_offset_ms) for e in conflicting[-2:]] == [
        ("deliver_guard_smoke_report", 120000), ("deliver_guard_report_of_clear_room", 120000)
    ]


# --- a batch validates the catalog once and selects every run from it ---------------


def test_runs_selected_from_one_validated_catalog_match_single_loads() -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    for scenario_id, condition in CELLS:
        assert select_scenario_run(seeds, scenario_id, "sensor_and_staff_reports", condition) == load_scenario_run(
            REPO_SCENARIOS, scenario_id, "sensor_and_staff_reports", condition
        )


def test_selecting_a_run_reads_no_file(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    seeds = load_seed_catalog(root)
    shutil.rmtree(root)  # anything that re-read or re-validated the files would fail
    loaded = select_scenario_run(seeds, SMOKE_IN_ROOM, "sensor_and_staff_reports", "delayed")
    assert loaded.context.scenario_instance_id == "smoke_in_room.delayed"


@pytest.mark.parametrize("forged", [
    pytest.param(lambda seeds: seeds.seeds, id="tuple-of-validated-seeds"),
    pytest.param(lambda seeds: list(seeds), id="list-of-seeds"),
])
def test_a_hand_built_seed_collection_is_not_a_validated_catalog(
    forged: Callable[[Any], object],
) -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    with pytest.raises(TypeError):
        select_scenario_run(forged(seeds), SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)


@pytest.mark.parametrize(("scenario_id", "version", "fields"), [
    pytest.param([SMOKE_IN_ROOM], "sensor_and_staff_reports", "scenario_id", id="unhashable-id"),
    pytest.param(SMOKE_IN_ROOM, None, "scenario_input_id", id="version-none"),
    pytest.param(1, 1, "scenario_id and scenario_input_id", id="both-not-strings"),
])
def test_direct_selection_with_non_string_ids_is_a_programming_error(
    scenario_id: Any, version: Any, fields: str
) -> None:
    # run_scenario rejects these as INVALID_RUN_REQUEST before selecting; a direct
    # caller gets a TypeError naming exactly the wrong fields, not "unhashable type".
    with pytest.raises(TypeError) as caught:
        select_scenario_run(load_seed_catalog(REPO_SCENARIOS), scenario_id, version, BASE_REPORTS)
    assert str(caught.value) == f"{fields} must be a string"


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", "Clean", "UNKNOWN_EVIDENCE_VARIANT",
                     id="unknown-condition"),
        pytest.param(SMOKE_IN_ROOM, "latest", "clean", "SCENARIO_NOT_FOUND",
                     id="no-latest-alias"),
    ],
)
def test_selecting_a_bad_request_is_rejected_like_loading(
    scenario_id: str, version: str, condition: str, code: str
) -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    with pytest.raises(ScenarioRequestError) as caught:
        select_scenario_run(seeds, scenario_id, version, condition)
    assert caught.value.code == code


def test_run_details_export_uses_expected_fields() -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, SMOKE_IN_ROOM, "sensor_and_staff_reports", "stale_irrelevant")
    details = loaded.context.to_dict()
    assert details == dataclasses.asdict(loaded.context)
    exported = json.dumps(details)
    assert json.loads(exported) == {
        "scenario_id": SMOKE_IN_ROOM,
        "scenario_input_id": "sensor_and_staff_reports",
        "scenario_instance_id": "smoke_in_room.stale_irrelevant",
        "evidence_variant": "stale_irrelevant",
        "source_path": "fire/smoke_in_room/sensor_and_staff_reports.json",
    }


def test_run_context_object_itself_is_not_json() -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)
    with pytest.raises(TypeError):
        json.dumps(loaded.context)  # callers must use to_dict()


@pytest.mark.parametrize(("scenario_id", "condition"), CASE_TESTS)
def test_condition_labels_stay_out_of_the_event_stream(
    scenario_id: str, condition: EvidenceVariant
) -> None:
    """Only evidence crosses to execution; the condition label stays in the context."""
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "sensor_and_staff_reports", condition)
    for event in loaded.events:
        assert set(type(event).model_fields) == {
            "event_id", "sequence", "event_type", "received_offset_ms", "evidence_input",
        }
        text = json.dumps(event.model_dump(mode="json"))
        assert "evidence_variant" not in text
        assert loaded.context.scenario_instance_id not in text


def test_missing_catalog_root_delivers_nothing(tmp_path: Path) -> None:
    with pytest.raises(SeedCatalogError) as caught:
        run_until_first_event(tmp_path / "missing", SMOKE_IN_ROOM, "sensor_and_staff_reports", "clean")
    assert caught.value.problems[0].code == "CATALOG_ROOT_NOT_FOUND"
