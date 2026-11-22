"""Scenario run loader: validation before execution and run context (#36)."""

import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from incident_platform.scenario.catalog import SeedCatalogError, load_seed_catalog
from incident_platform.scenario.model import EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.run import (
    LoadedScenario,
    ScenarioRequestError,
    ScenarioRunContext,
    load_scenario_run,
    select_scenario_run,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

REPO_SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios"
SEEDS = {
    "fire-smoke-room-01": "fire/fire-smoke-room-01/r1.json",
    "equipment-ahu-fan-fault-01": "equipment/equipment-ahu-fan-fault-01/r1.json",
}
CELLS = [(scenario_id, condition) for scenario_id in SEEDS for condition in EVIDENCE_VARIANTS]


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
    shutil.copytree(REPO_SCENARIOS, root)
    return root


# --- valid runs ----------------------------------------------------------------------


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
def test_every_cell_loads_with_its_run_context(
    scenario_id: str, condition: EvidenceVariant
) -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "r1", condition)
    assert loaded.context == ScenarioRunContext(
        scenario_id=scenario_id,
        scenario_version="r1",
        scenario_instance_id=f"{scenario_id}.{condition}",
        evidence_variant=condition,
        source_path=SEEDS[scenario_id],
    )
    [seed] = [s for s in load_seed_catalog(REPO_SCENARIOS) if s.path == SEEDS[scenario_id]]
    assert loaded.events == generate_variant(seed.base, condition).instance.events


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
def test_event_stream_is_in_delivery_order(scenario_id: str, condition: EvidenceVariant) -> None:
    events = load_scenario_run(REPO_SCENARIOS, scenario_id, "r1", condition).events
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    offsets = [e.received_offset_ms for e in events]
    assert offsets == sorted(offsets)


def test_run_context_uses_run_record_names() -> None:
    names = {f.name for f in dataclasses.fields(ScenarioRunContext)}
    assert names == {
        "scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant",
        "source_path",
    }


def test_runner_receives_no_oracle() -> None:
    assert {f.name for f in dataclasses.fields(LoadedScenario)} == {"context", "events"}
    loaded = load_scenario_run(REPO_SCENARIOS, "fire-smoke-room-01", "r1", "conflicting")
    text = json.dumps([e.model_dump(mode="json") for e in loaded.events])
    assert "conflicts_with" not in text and "unresolved" not in text


def test_loading_is_repeatable_and_immutable() -> None:
    first = load_scenario_run(REPO_SCENARIOS, "equipment-ahu-fan-fault-01", "r1", "delayed")
    second = load_scenario_run(REPO_SCENARIOS, "equipment-ahu-fan-fault-01", "r1", "delayed")
    assert first == second
    assert isinstance(first.events, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.context.scenario_version = "r2"


# --- invalid requests and files stop the run before any event -----------------------


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param("fire-smoke-room-01", "r1", "irrelevant", "UNKNOWN_EVIDENCE_VARIANT",
                     id="split-condition-name"),
        pytest.param("fire-smoke-room-01", "r1", "Clean", "UNKNOWN_EVIDENCE_VARIANT",
                     id="condition-case"),
        pytest.param("fire-smoke-room-01", "r1", "", "UNKNOWN_EVIDENCE_VARIANT",
                     id="condition-empty"),
        pytest.param("fire-smoke-room-99", "r1", "clean", "SCENARIO_NOT_FOUND", id="unknown-id"),
        pytest.param("Fire-Smoke-Room-01", "r1", "clean", "SCENARIO_NOT_FOUND", id="id-case"),
        pytest.param("fire-smoke-room-01", "r3", "clean", "SCENARIO_NOT_FOUND",
                     id="unknown-version"),
        pytest.param("fire-smoke-room-01", "latest", "clean", "SCENARIO_NOT_FOUND",
                     id="no-latest-alias"),
        pytest.param("fire-smoke-room-01", "", "clean", "SCENARIO_NOT_FOUND",
                     id="version-required"),
        pytest.param("fire-smoke-room-01", "R1", "clean", "SCENARIO_NOT_FOUND",
                     id="version-case"),
        pytest.param("fire-smoke-room-01", " r1", "clean", "SCENARIO_NOT_FOUND",
                     id="version-not-trimmed"),
        pytest.param("fire-smoke-room-01", "r1", None, "UNKNOWN_EVIDENCE_VARIANT",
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


def test_not_found_lists_available_versions() -> None:
    with pytest.raises(ScenarioRequestError) as caught:
        load_scenario_run(REPO_SCENARIOS, "fire-smoke-room-01", "r3", "clean")
    assert caught.value.to_dict() == {
        "code": "SCENARIO_NOT_FOUND",
        "detail": {
            "scenario_id": "fire-smoke-room-01",
            "scenario_version": "r3",
            "available_versions": ["r1", "r2"],
        },
    }


def _break(root: Path, relative: str, text: str) -> None:
    (root / relative).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("relative", "text"),
    [
        pytest.param(SEEDS["fire-smoke-room-01"], "{", id="requested-file-malformed"),
        pytest.param(SEEDS["equipment-ahu-fan-fault-01"], "{", id="other-file-malformed"),
        pytest.param("fire/notes.txt", "draft", id="stray-file"),
    ],
)
def test_invalid_catalog_delivers_nothing(tmp_path: Path, relative: str, text: str) -> None:
    root = copy_seeds(tmp_path)
    _break(root, relative, text)
    delivered: list[EvidenceInjectionEvent] = []
    with pytest.raises(SeedCatalogError):
        delivered = run_until_first_event(root, "fire-smoke-room-01", "r1", "clean")
    assert delivered == []


def test_invalid_content_in_requested_seed_delivers_nothing(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    path = root / SEEDS["fire-smoke-room-01"]
    document = json.loads(path.read_text(encoding="utf-8"))
    document["events"][1]["received_offset_ms"] = 1  # earlier than event 1: misordered
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SeedCatalogError) as caught:
        run_until_first_event(root, "fire-smoke-room-01", "r1", "clean")
    [problem] = caught.value.problems
    assert problem.code == "INVALID_ARTIFACT"
    assert problem.detail["violations"][0]["code"] == "EVENTS_OUT_OF_ORDER"


def _edit_fire(root: Path, change: Callable[[dict[str, Any]], None]) -> None:
    path = root / SEEDS["fire-smoke-room-01"]
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        pytest.param(lambda d: d.update(schema_version="1.1.0"), "UNSUPPORTED_SCHEMA_VERSION",
                     id="unsupported-schema-version"),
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
        delivered = run_until_first_event(root, "fire-smoke-room-01", "r1", "clean")
    assert caught.value.problems[0].detail["code"] == code
    assert delivered == []


def test_each_version_loads_its_own_content(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    r2 = root / "fire/fire-smoke-room-01/r2.json"
    document = json.loads((root / SEEDS["fire-smoke-room-01"]).read_text(encoding="utf-8"))
    document["scenario_version"] = "r2"
    document["events"][3]["received_offset_ms"] = 125000
    r2.write_text(json.dumps(document), encoding="utf-8")

    r1_run = load_scenario_run(root, "fire-smoke-room-01", "r1", "clean")
    r2_run = load_scenario_run(root, "fire-smoke-room-01", "r2", "clean")
    assert (r1_run.context.scenario_version, r1_run.events[3].received_offset_ms) == ("r1", 120000)
    assert (r2_run.context.scenario_version, r2_run.events[3].received_offset_ms) == ("r2", 125000)
    assert r2_run.context.source_path == "fire/fire-smoke-room-01/r2.json"
    with pytest.raises(ScenarioRequestError) as caught:
        load_scenario_run(root, "fire-smoke-room-01", "r3", "clean")
    assert caught.value.detail["available_versions"] == ["r1", "r2"]


def test_ties_in_a_loaded_stream_follow_the_tie_break_rule(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    # Re-delivery at the original's offset and an injection at an existing offset.
    _edit_fire(root, lambda d: d["variants"]["duplicate"]["redeliver"][0].update(after_ms=0))
    _edit_fire(root, lambda d: d["variants"]["conflicting"]["inject"][0].update(
        received_offset_ms=120000))
    duplicate = load_scenario_run(root, "fire-smoke-room-01", "r1", "duplicate").events
    assert [(e.event_id, e.received_offset_ms) for e in duplicate[:2]] == [
        ("evt-001", 2000), ("evt-001.dup1", 2000)
    ]
    conflicting = load_scenario_run(root, "fire-smoke-room-01", "r1", "conflicting").events
    assert [(e.event_id, e.received_offset_ms) for e in conflicting[-2:]] == [
        ("evt-004", 120000), ("evt-c01", 120000)
    ]


# --- a batch validates the catalog once and selects every run from it ---------------


def test_runs_selected_from_one_validated_catalog_match_single_loads() -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    for scenario_id, condition in CELLS:
        assert select_scenario_run(seeds, scenario_id, "r1", condition) == load_scenario_run(
            REPO_SCENARIOS, scenario_id, "r1", condition
        )


def test_selecting_a_run_reads_no_file(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path)
    seeds = load_seed_catalog(root)
    shutil.rmtree(root)  # anything that re-read or re-validated the files would fail
    loaded = select_scenario_run(seeds, "fire-smoke-room-01", "r1", "delayed")
    assert loaded.context.scenario_instance_id == "fire-smoke-room-01.delayed"


@pytest.mark.parametrize("forged", [
    pytest.param(lambda seeds: seeds.seeds, id="tuple-of-validated-seeds"),
    pytest.param(lambda seeds: list(seeds), id="list-of-seeds"),
])
def test_a_hand_built_seed_collection_is_not_a_validated_catalog(
    forged: Callable[[Any], object],
) -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    with pytest.raises(TypeError):
        select_scenario_run(forged(seeds), "fire-smoke-room-01", "r1", "clean")


@pytest.mark.parametrize(("scenario_id", "version", "fields"), [
    pytest.param(["fire-smoke-room-01"], "r1", "scenario_id", id="unhashable-id"),
    pytest.param("fire-smoke-room-01", None, "scenario_version", id="version-none"),
    pytest.param(1, 1, "scenario_id and scenario_version", id="both-not-strings"),
])
def test_direct_selection_with_non_string_ids_is_a_programming_error(
    scenario_id: Any, version: Any, fields: str
) -> None:
    # run_scenario rejects these as INVALID_RUN_REQUEST before selecting; a direct
    # caller gets a TypeError naming exactly the wrong fields, not "unhashable type".
    with pytest.raises(TypeError) as caught:
        select_scenario_run(load_seed_catalog(REPO_SCENARIOS), scenario_id, version, "clean")
    assert str(caught.value) == f"{fields} must be a string"


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param("fire-smoke-room-01", "r1", "Clean", "UNKNOWN_EVIDENCE_VARIANT",
                     id="unknown-condition"),
        pytest.param("fire-smoke-room-01", "latest", "clean", "SCENARIO_NOT_FOUND",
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


def test_run_context_serializes_through_its_public_api() -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, "fire-smoke-room-01", "r1", "stale_irrelevant")
    exported = json.dumps(loaded.context.to_dict())
    assert json.loads(exported) == {
        "scenario_id": "fire-smoke-room-01",
        "scenario_version": "r1",
        "scenario_instance_id": "fire-smoke-room-01.stale_irrelevant",
        "evidence_variant": "stale_irrelevant",
        "source_path": "fire/fire-smoke-room-01/r1.json",
    }


def test_run_context_object_itself_is_not_json() -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, "fire-smoke-room-01", "r1", "clean")
    with pytest.raises(TypeError):
        json.dumps(loaded.context)  # callers must use to_dict()


def test_to_dict_covers_every_context_field() -> None:
    loaded = load_scenario_run(REPO_SCENARIOS, "equipment-ahu-fan-fault-01", "r1", "missing")
    assert set(loaded.context.to_dict()) == {f.name for f in dataclasses.fields(loaded.context)}
    assert loaded.context.to_dict() == dataclasses.asdict(loaded.context)


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
def test_condition_labels_stay_out_of_the_event_stream(
    scenario_id: str, condition: EvidenceVariant
) -> None:
    """Only evidence crosses to execution; the condition label stays in the context."""
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "r1", condition)
    for event in loaded.events:
        assert set(type(event).model_fields) == {
            "event_id", "sequence", "event_type", "received_offset_ms", "evidence_input",
        }
        text = json.dumps(event.model_dump(mode="json"))
        assert "evidence_variant" not in text
        assert loaded.context.scenario_instance_id not in text


def test_missing_catalog_root_delivers_nothing(tmp_path: Path) -> None:
    with pytest.raises(SeedCatalogError) as caught:
        run_until_first_event(tmp_path / "missing", "fire-smoke-room-01", "r1", "clean")
    assert caught.value.problems[0].code == "CATALOG_ROOT_NOT_FOUND"
