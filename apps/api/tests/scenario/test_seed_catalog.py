"""Check the case catalog and its coverage of each evidence condition."""

import copy
import json
import os
import pickle
import shutil
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from incident_platform.contracts.strict_json import UNSAFE_INTEGER
from incident_platform.scenario.case_sets import (
    AIR_HANDLER_FAN_FAULT,
    REPORTS_WITH_COPIES,
    SMOKE_IN_ROOM,
)
from incident_platform.scenario.catalog import (
    UNEXPECTED_CATALOG_FILE,
    SeedCatalogError,
    SeedScenario,
    ValidatedCatalog,
    coverage_matrix,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.loader import dump_scenario, parse_scenario
from incident_platform.scenario.model import BASE_REPORTS, EvidenceVariant
from incident_platform.scenario.validate import main
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    ExpectedEvidenceChanges,
    generate_variant,
)

REPO_SCENARIOS = Path(__file__).resolve().parents[4] / "scenarios"
FIRE = "fire/smoke_in_room/sensor_and_staff_reports.json"
EQUIPMENT = "equipment/air_handler_fan_fault/sensor_and_staff_reports.json"
FIRE_SOURCE_CHECKS = "fire/smoke_in_room/reports_with_copies.json"
FIRE_FAMILY_COPY = "fire/smoke-and-airflow-check/sample.json"
EQUIPMENT_FAMILY_COPY = "equipment/smoke-and-airflow-check/sample.json"
WRONG_FAMILY = "fire/air-handler-check/sample.json"


@pytest.fixture(scope="module")
def seeds() -> dict[str, SeedScenario]:
    catalog = load_seed_catalog(REPO_SCENARIOS)
    release = select_scenario_inputs(catalog, (
        (SMOKE_IN_ROOM, "sensor_and_staff_reports"), (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports"),
    ))
    return {seed.path: seed for seed in release}


# --- the committed seed catalog ------------------------------------------------------


def test_catalog_holds_one_valid_seed_per_family(seeds: dict[str, SeedScenario]) -> None:
    assert sorted(seeds) == [EQUIPMENT, FIRE]
    assert seeds[FIRE].base.incident_families == ("fire_smoke",)
    assert seeds[EQUIPMENT].base.incident_families == ("equipment_utility",)


def test_every_matrix_cell_is_covered(seeds: dict[str, SeedScenario]) -> None:
    matrix = coverage_matrix(select_scenario_inputs(load_seed_catalog(REPO_SCENARIOS), (
        (SMOKE_IN_ROOM, "sensor_and_staff_reports"), (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports"),
    )))
    assert len(matrix) == 12
    assert {cell: ids for cell, ids in matrix.items() if not ids} == {}
    assert matrix[("fire_smoke", "conflicting")] == ("smoke_in_room.conflicting",)
    assert matrix[("equipment_utility", "delayed")] == ("air_handler_fan_fault.delayed",)


def test_matrix_ids_are_the_generated_instance_ids(seeds: dict[str, SeedScenario]) -> None:
    # IDs from the table must match the generated cases.
    matrix = coverage_matrix(select_scenario_inputs(load_seed_catalog(REPO_SCENARIOS), (
        (SMOKE_IN_ROOM, "sensor_and_staff_reports"), (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports"),
    )))
    for seed in seeds.values():
        for condition in EVIDENCE_VARIANTS:
            generated = generate_variant(seed.base, condition).instance.scenario_instance_id
            for family in seed.base.incident_families:
                assert generated in matrix[(family, condition)]


# Explicit expected outcome of every cell: delivery order (event_id, received offset)
# and the changes expected from each case rule.
Timeline = list[tuple[str, int]]
EXPECTED: dict[tuple[str, EvidenceVariant], tuple[Timeline, ExpectedEvidenceChanges]] = {
    (FIRE, BASE_REPORTS): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_high_heat_reading", 5000), ("deliver_camera_smoke_report", 20000), ("deliver_guard_smoke_report", 120000)],
        ExpectedEvidenceChanges(BASE_REPORTS),
    ),
    (FIRE, "missing"): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_camera_smoke_report", 20000), ("deliver_guard_smoke_report", 120000)],
        ExpectedEvidenceChanges("missing", missing_evidence_ids=("ev-hd-201-high",)),
    ),
    (FIRE, "delayed"): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_high_heat_reading", 5000), ("deliver_guard_smoke_report", 120000), ("deliver_camera_smoke_report", 200000)],
        ExpectedEvidenceChanges("delayed", delayed_evidence=(("camera_smoke_at_room_door", 180000),)),
    ),
    (FIRE, "duplicate"): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_room_smoke_alarm.repeat_1", 3000), ("deliver_high_heat_reading", 5000), ("deliver_camera_smoke_report", 20000),
         ("deliver_room_smoke_alarm.repeat_2", 32000), ("deliver_guard_smoke_report", 120000)],
        ExpectedEvidenceChanges("duplicate", redelivery_events=(
            ("deliver_room_smoke_alarm.repeat_1", "ev-sd-201-alarm"), ("deliver_room_smoke_alarm.repeat_2", "ev-sd-201-alarm"))),
    ),
    (FIRE, "conflicting"): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_high_heat_reading", 5000), ("deliver_camera_smoke_report", 20000), ("deliver_guard_report_of_clear_room", 110000),
         ("deliver_guard_smoke_report", 120000)],
        ExpectedEvidenceChanges("conflicting", unresolved_conflicts=(
            ("guard_report_of_clear_room",
             ("ev-sd-201-alarm", "ev-hd-201-high", "camera_smoke_at_room_door", "guard_report_of_smoke")),
        )),
    ),
    (FIRE, "stale_irrelevant"): (
        [("deliver_room_smoke_alarm", 2000), ("deliver_high_heat_reading", 5000), ("deliver_old_smoke_test_alarm", 8000), ("deliver_camera_smoke_report", 20000),
         ("deliver_unrelated_filter_report", 60000), ("deliver_guard_smoke_report", 120000)],
        ExpectedEvidenceChanges("stale_irrelevant", flagged_evidence=(
            ("ev-sd-201-test-alarm", "stale"), ("ev-report-ahu-5-filter", "irrelevant"))),
    ),
    (EQUIPMENT, BASE_REPORTS): (
        [("deliver_fan_fault_report", 1000), ("deliver_room_temperature_reading", 121000), ("deliver_higher_room_temperature_reading", 240000), ("deliver_broken_belt_report", 420000)],
        ExpectedEvidenceChanges(BASE_REPORTS),
    ),
    (EQUIPMENT, "missing"): (
        [("deliver_fan_fault_report", 1000), ("deliver_room_temperature_reading", 121000), ("deliver_higher_room_temperature_reading", 240000)],
        ExpectedEvidenceChanges("missing", missing_evidence_ids=("technician_report_of_broken_belt",)),
    ),
    (EQUIPMENT, "delayed"): (
        [("deliver_room_temperature_reading", 121000), ("deliver_higher_room_temperature_reading", 240000), ("deliver_fan_fault_report", 301000), ("deliver_broken_belt_report", 420000)],
        ExpectedEvidenceChanges("delayed", delayed_evidence=(("ev-ahu-3-fan-fault", 300000),)),
    ),
    (EQUIPMENT, "duplicate"): (
        [("deliver_fan_fault_report", 1000), ("deliver_fan_fault_report.repeat_1", 61000), ("deliver_room_temperature_reading", 121000), ("deliver_higher_room_temperature_reading", 240000),
         ("deliver_broken_belt_report", 420000)],
        ExpectedEvidenceChanges("duplicate", redelivery_events=(("deliver_fan_fault_report.repeat_1", "ev-ahu-3-fan-fault"),)),
    ),
    (EQUIPMENT, "conflicting"): (
        [("deliver_fan_fault_report", 1000), ("deliver_normal_airflow_report", 70000), ("deliver_room_temperature_reading", 121000), ("deliver_higher_room_temperature_reading", 240000),
         ("deliver_broken_belt_report", 420000)],
        ExpectedEvidenceChanges("conflicting", unresolved_conflicts=(
            ("ev-ahu-3-airflow-normal", ("ev-ahu-3-fan-fault", "technician_report_of_broken_belt")),)),
    ),
    (EQUIPMENT, "stale_irrelevant"): (
        [("deliver_fan_fault_report", 1000), ("deliver_yesterday_temperature_reading", 5000), ("deliver_room_temperature_reading", 121000), ("deliver_unrelated_lobby_light_report", 150000),
         ("deliver_higher_room_temperature_reading", 240000), ("deliver_broken_belt_report", 420000)],
        ExpectedEvidenceChanges("stale_irrelevant", flagged_evidence=(
            ("ev-ts-301-temp-yesterday", "stale"), ("ev-report-lobby-light", "irrelevant"))),
    ),
}
CELLS = [(seed, condition) for seed in (FIRE, EQUIPMENT) for condition in EVIDENCE_VARIANTS]


def test_expected_outcomes_cover_exactly_the_matrix() -> None:
    assert sorted(EXPECTED) == sorted(CELLS)


@pytest.mark.parametrize(("seed_path", "condition"), [
    pytest.param(path, condition, id=f"{Path(path).parent.name}-{condition.replace('_', '-')}")
    for path, condition in CELLS
])
def test_created_scenario_keeps_expected_events_and_sources(
    seeds: dict[str, SeedScenario], seed_path: str, condition: EvidenceVariant
) -> None:
    base = seeds[seed_path].base
    variant = generate_variant(base, condition)
    instance = variant.instance
    timeline, expected_changes = EXPECTED[(seed_path, condition)]
    assert [(event.event_id, event.received_offset_ms) for event in instance.events] == timeline
    assert variant.expected_changes == expected_changes
    assert parse_scenario(json.loads(json.dumps(dump_scenario(instance)))) == instance
    authored = {e.evidence_input.evidence_id: e.evidence_input for e in base.events}
    authored |= {e.evidence_id: e for e in base.reserve_evidence}
    for event in instance.events:
        evidence = event.evidence_input
        assert evidence.identity_content() == authored[evidence.evidence_id].identity_content()
        assert evidence.observed_offset_ms <= event.received_offset_ms


# The source profile points to the exact bytes of each case file.
SEED_DIGESTS = {
    "equipment/air_handler_fan_fault/reports_with_copies.json": "f05cb6d0cc5d2d87e6f96506bc90db824be526ea64c193343028a69dbeaf802c",
    "equipment/air_handler_fan_fault/sensor_and_staff_reports.json": "02241b7b5356db891d414fdbaf4fd1c82815643e032e0b86cbab60b8c55ecc2c",
    "equipment/backup_power_fault/reports_with_copies.json": "8e82d21ebad5c600682c8d27b7c6b118531324a1e7fa434a984941fb3178f00c",
    "equipment/power_and_cooling_faults/reports_with_copies.json": "e11282e70655c1fcc4efb6267c0081fc170c1e290fc4051029c11c3a6c36b105",
    "equipment/weak_cooling/reports_with_copies.json": "65d738692dbeb1b8f8b29b10768567fc76d65fa7e771e64d5bf0999b9c2dfb31",
    "fire/smoke_in_corridor/reports_with_copies.json": "c16c5b45e2bb397efe2d22910d7dba2630bf7f8b0481508c2ac1599b98ffeed5",
    "fire/smoke_in_room/reports_with_copies.json": "392ee3eea8b48616241cb3bef5bed3dd91d8f0fd0ab54f3a4a52536963c3783e",
    "fire/smoke_in_room/sensor_and_staff_reports.json": "9aef4995110804c4ebc8b5098f77a4e5e01af53540a7f377fed4bb73d671cd4a",
    "fire/smoke_in_several_areas/reports_with_copies.json": "524f76c40d3ac909dbd1ba7c53d7e2b0f25e320f66a7fcdabfbd886bb7dfa46f",
    "fire/smoke_near_power_panel/reports_with_copies.json": "db6e79c99dad7bad1668733c42893803d5ee7f58ed0a1efab686a2134acdcc57",
}


def test_seed_content_matches_the_recorded_hashes() -> None:
    digests = {}
    for path in sorted(REPO_SCENARIOS.rglob("*.json")):
        digests[path.relative_to(REPO_SCENARIOS).as_posix()] = sha256(path.read_bytes()).hexdigest()
    assert digests == SEED_DIGESTS


def test_catalog_generation_is_repeatable() -> None:
    first, second = load_seed_catalog(REPO_SCENARIOS), load_seed_catalog(REPO_SCENARIOS)
    assert [s.path for s in first] == [s.path for s in second]
    for a, b in zip(first, second, strict=True):
        for condition in EVIDENCE_VARIANTS:
            assert dump_scenario(generate_variant(a.base, condition).instance) == dump_scenario(
                generate_variant(b.base, condition).instance
            )


@pytest.mark.parametrize("seed_path", [
    pytest.param(FIRE, id="smoke-in-room"),
    pytest.param(EQUIPMENT, id="air-handler-fan-fault"),
])
def test_expected_changes_match_delivered_evidence(
    seeds: dict[str, SeedScenario], seed_path: str
) -> None:
    base = seeds[seed_path].base

    def delivered(condition: EvidenceVariant) -> set[str]:
        events = generate_variant(base, condition).instance.events
        return {e.evidence_input.evidence_id for e in events}

    clean = delivered(BASE_REPORTS)
    missing = generate_variant(base, "missing").expected_changes.missing_evidence_ids
    assert set(missing) <= clean
    assert not set(missing) & delivered("missing")

    conflicting = generate_variant(base, "conflicting").expected_changes.unresolved_conflicts
    for evidence_id, others in conflicting:
        assert {evidence_id, *others} <= delivered("conflicting")

    flagged = generate_variant(base, "stale_irrelevant").expected_changes.flagged_evidence
    assert {evidence_id for evidence_id, _ in flagged} <= delivered("stale_irrelevant") - clean
    assert {flag for _, flag in flagged} == {"stale", "irrelevant"}


def test_combined_scenario_covers_both_families(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    (root / EQUIPMENT).unlink()
    edit(FIRE, lambda d: d.update(incident_families=["fire_smoke", "equipment_utility"]))(root)
    matrix = coverage_matrix(load_seed_catalog(root))
    assert all(ids == (f"smoke_in_room.{c}",) for (_, c), ids in matrix.items())


@pytest.mark.parametrize("seed_path", [
    pytest.param(FIRE, id="smoke-in-room"),
    pytest.param(EQUIPMENT, id="air-handler-fan-fault"),
])
def test_delayed_cell_keeps_observed_time(
    seeds: dict[str, SeedScenario], seed_path: str
) -> None:
    base = seeds[seed_path].base
    clean = {e.evidence_input.evidence_id: e for e in base.events}
    variant = generate_variant(base, "delayed")
    for evidence_id, delay_ms in variant.expected_changes.delayed_evidence:
        delayed = next(e for e in variant.instance.events
                       if e.evidence_input.evidence_id == evidence_id)
        original = clean[evidence_id]
        assert delayed.evidence_input.observed_offset_ms == (
            original.evidence_input.observed_offset_ms
        )
        assert delayed.received_offset_ms == original.received_offset_ms + delay_ms


# --- invalid catalogs fail before execution ------------------------------------------


Problems = list[tuple[str, str]]


def copy_seeds(root: Path) -> Path:
    # These tests use the two original sources.
    for relative in (FIRE, EQUIPMENT):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_SCENARIOS / relative, destination)
    return root


def move(source: str, target: str) -> Callable[[Path], None]:
    def mutate(root: Path) -> None:
        (root / target).parent.mkdir(parents=True, exist_ok=True)
        (root / source).rename(root / target)

    return mutate


def edit(path: str, change: Callable[[Any], None]) -> Callable[[Path], None]:
    def mutate(root: Path) -> None:
        document = json.loads((root / path).read_text(encoding="utf-8"))
        change(document)
        (root / path).write_text(json.dumps(document), encoding="utf-8")

    return mutate


def write(path: str, text: str) -> Callable[[Path], None]:
    def mutate(root: Path) -> None:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")

    return mutate


def _both_families(root: Path) -> None:
    edit(FIRE, lambda d: d.update(
        scenario_id="smoke-and-airflow-check",
        scenario_input_id="sample",
        incident_families=["fire_smoke", "equipment_utility"],
    ))(root)
    move(FIRE, FIRE_FAMILY_COPY)(root)
    write(EQUIPMENT_FAMILY_COPY, (root / FIRE_FAMILY_COPY).read_text(encoding="utf-8"))(root)


def _report_in_wrong_family(root: Path) -> None:
    edit(EQUIPMENT, lambda d: d.update(
        scenario_id="air-handler-check",
        scenario_input_id="sample",
    ))(root)
    move(EQUIPMENT, WRONG_FAMILY)(root)


def _first_violation(problem: dict[str, Any]) -> str:
    detail = problem["detail"]
    return str(detail["violations"][0]["code"] if "violations" in detail else detail["code"])


CATALOG_CASES: list[tuple[str, Callable[[Path], None], Problems]] = [
    ("wrong-case-folder", move(FIRE, "fire/wrong-room/sensor_and_staff_reports.json"),
     [("fire/wrong-room/sensor_and_staff_reports.json", "PATH_IDENTITY_MISMATCH")]),
    ("path-for-other-source", move(FIRE, FIRE_SOURCE_CHECKS),
     [(FIRE_SOURCE_CHECKS, "PATH_IDENTITY_MISMATCH")]),
    ("extra-nesting", move(FIRE, "fire/smoke-in-room/reports/sensor_and_staff_reports.json"),
     [("fire/smoke-in-room/reports/sensor_and_staff_reports.json", "PATH_IDENTITY_MISMATCH")]),
    ("unknown-family-directory", move(FIRE, "water/smoke-in-room/sensor_and_staff_reports.json"),
     [("water/smoke-in-room/sensor_and_staff_reports.json", "UNKNOWN_FAMILY_DIRECTORY")]),
    ("seed-in-wrong-family", _report_in_wrong_family,
     [(WRONG_FAMILY, "FAMILY_DIRECTORY_MISMATCH")]),
    ("one-id-two-families", _both_families,
     [(EQUIPMENT_FAMILY_COPY, "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
      (FIRE_FAMILY_COPY, "SCENARIO_ID_IN_SEVERAL_FAMILIES")]),
    ("unexpected-file", write("fire/notes.txt", "draft"), [("fire/notes.txt", UNEXPECTED_CATALOG_FILE)]),
    ("invalid-json", write(FIRE, "{"), [(FIRE, "INVALID_ARTIFACT")]),
    ("upper-case-extension", move(FIRE, "fire/smoke-in-room/sensor-and-staff-reports.JSON"),
     [("fire/smoke-in-room/sensor-and-staff-reports.JSON", UNEXPECTED_CATALOG_FILE)]),
    ("file-at-root", move(FIRE, "reports.json"), [("reports.json", "UNKNOWN_FAMILY_DIRECTORY")]),
    ("seed-directly-in-family", move(FIRE, "fire/reports.json"),
     [("fire/reports.json", "PATH_IDENTITY_MISMATCH")]),
]


@pytest.mark.parametrize(
    ("mutate", "expected"), [pytest.param(m, e, id=name) for name, m, e in CATALOG_CASES]
)
def test_rejects_catalog(tmp_path: Path, mutate: Callable[[Path], None], expected: Problems) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    mutate(root)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == expected


ARTIFACT_CASES: list[tuple[str, Callable[[Any], None], str]] = [
    ("schema-missing-field", lambda d: d.pop("difficulty"), "missing"),
    ("schema-unknown-field", lambda d: d.update(expected_actions=[]), "extra_forbidden"),
    ("wrong-artifact-family", lambda d: d.update(schema_id="scenario_definition"),
     "UNKNOWN_SCHEMA_ID"),
    ("reference-unknown-evidence", lambda d: d["variants"]["missing"].update(leave_out=["ev-nope"]),
     "UNKNOWN_EVIDENCE_REF"),
    ("reference-unknown-conflict",
     lambda d: d["variants"]["conflicting"]["inject"][0].update(conflicts_with=["ev-nope"]),
     "UNKNOWN_EVIDENCE_REF"),
    ("timestamp-observed-after-received",
     lambda d: d["events"][0]["evidence_input"].update(observed_offset_ms=2001),
     "OBSERVED_AFTER_RECEIVED"),
    ("timestamp-not-integer", lambda d: d["events"][0].update(received_offset_ms="2000"),
     "int_type"),
    ("timestamp-negative-received", lambda d: d["events"][0].update(received_offset_ms=-1),
     "greater_than_equal"),
    # Files pass the strict JSON decoder first, so unsafe integers stop there.
    ("timestamp-unsafe-observed",
     lambda d: d["events"][0]["evidence_input"].update(observed_offset_ms=-(2**53)),
     UNSAFE_INTEGER),
    ("order-received-decreases", lambda d: d["events"][1].update(received_offset_ms=1999),
     "EVENTS_OUT_OF_ORDER"),
    ("order-sequence-gap", lambda d: d["events"][3].update(sequence=5), "SEQUENCE_NOT_CONTIGUOUS"),
    ("processing_steps-empty", lambda d: d["events"][0]["evidence_input"].update(processing_steps=[]),
     "too_short"),
]


@pytest.mark.parametrize(
    ("change", "code"), [pytest.param(c, code, id=name) for name, c, code in ARTIFACT_CASES]
)
def test_invalid_seed_content_is_reported_with_its_code(
    tmp_path: Path, change: Callable[[Any], None], code: str
) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    edit(FIRE, change)(root)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    [problem] = caught.value.problems
    assert (problem.path, problem.code) == (FIRE, "INVALID_ARTIFACT")
    assert _first_violation(problem.to_dict()) == code


def test_every_invalid_file_is_reported_in_path_order(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    write(FIRE, "{")(root)
    write("equipment/readme.md", "x")(root)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("equipment/readme.md", UNEXPECTED_CATALOG_FILE),
        (FIRE, "INVALID_ARTIFACT"),
    ]


def test_gitkeep_anywhere_is_ignored(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    write("fire/smoke-in-room/.gitkeep", "")(root)
    assert [s.path for s in load_seed_catalog(root)] == [EQUIPMENT, FIRE]


def test_catalog_rejects_copy_at_a_different_path(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    copied_path = "fire/smoke_in_room/copied_reports.json"
    shutil.copy2(root / FIRE, root / copied_path)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    [problem] = caught.value.problems
    assert (problem.path, problem.code) == (copied_path, "PATH_IDENTITY_MISMATCH")
    assert problem.detail["expected_path"] == FIRE


def test_missing_root_is_an_error_not_an_empty_catalog(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-dir"
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(missing)
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "CATALOG_ROOT_NOT_FOUND")]
    # Problems carry catalog-relative paths only, so reports never leak host paths.
    exported = json.dumps(caught.value.to_dict())
    assert str(tmp_path) not in exported and tmp_path.as_posix() not in exported


def test_mixed_problems_are_sorted_by_path(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    _both_families(root)  # adds two SCENARIO_ID_IN_SEVERAL_FAMILIES, found after the scan
    write("fire/zz-notes.txt", "x")(root)
    write("equipment/aa-notes.txt", "x")(root)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("equipment/aa-notes.txt", UNEXPECTED_CATALOG_FILE),
        (EQUIPMENT_FAMILY_COPY, "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
        (FIRE_FAMILY_COPY, "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
        ("fire/zz-notes.txt", UNEXPECTED_CATALOG_FILE),
    ]


def test_symlink_to_a_file_outside_the_root_is_reported_not_read(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    outside = tmp_path / "outside.json"
    outside.write_text("{", encoding="utf-8")  # would be INVALID_ARTIFACT if it were read
    (root / FIRE_SOURCE_CHECKS).symlink_to(outside)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        (FIRE_SOURCE_CHECKS, "SYMLINK_NOT_ALLOWED")
    ]


def test_symlink_inside_the_root_and_broken_symlinks_are_reported(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    linked_path = str(Path(FIRE).with_name("linked_reports.json"))
    (root / linked_path).symlink_to(root / FIRE)
    (root / "equipment/broken.json").symlink_to(tmp_path / "missing.json")
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("equipment/broken.json", "SYMLINK_NOT_ALLOWED"),
        (linked_path, "SYMLINK_NOT_ALLOWED"),
    ]


def test_symlinked_directory_is_reported_and_not_entered(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "reports.json").write_text("{", encoding="utf-8")
    (root / "fire/linked-dir").symlink_to(outside)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/linked-dir", "SYMLINK_NOT_ALLOWED")
    ]


def test_named_pipe_is_reported_and_never_opened(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    os.mkfifo(root / "fire" / "pipe.json")  # opening it for reading would block
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/pipe.json", UNEXPECTED_CATALOG_FILE)
    ]


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_unreadable_file_is_an_operational_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    root = copy_seeds(tmp_path / "scenarios")

    def unreadable(self: Path) -> bytes:
        raise error(f"cannot read {self}")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(error):
        load_seed_catalog(root)


def test_unlistable_directory_is_an_operational_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = copy_seeds(tmp_path / "scenarios")

    def unlistable(path: Any) -> Any:
        raise PermissionError(f"cannot list {path}")

    monkeypatch.setattr(os, "scandir", unlistable)
    with pytest.raises(PermissionError):
        load_seed_catalog(root)


def test_empty_catalog_leaves_every_cell_uncovered(tmp_path: Path) -> None:
    write("fire/.gitkeep", "")(tmp_path)
    catalog = load_seed_catalog(tmp_path)
    assert catalog.seeds == ()
    assert set(coverage_matrix(catalog)) == {
        (family, condition)
        for family in ("fire_smoke", "equipment_utility")
        for condition in EVIDENCE_VARIANTS
    }
    assert all(ids == () for ids in coverage_matrix(catalog).values())


# --- the checked catalog ---------------------------------------------------------


def test_only_the_loader_creates_a_validated_catalog() -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS).seeds
    with pytest.raises(TypeError):
        ValidatedCatalog(seeds)  # a hand-built collection cannot pass as validated
    with pytest.raises(TypeError):
        ValidatedCatalog(seeds, _token=object())


def test_validated_catalog_cannot_be_subclassed_or_changed() -> None:
    catalog = select_scenario_inputs(load_seed_catalog(REPO_SCENARIOS), (
        (SMOKE_IN_ROOM, "sensor_and_staff_reports"), (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports"),
    ))
    with pytest.raises(TypeError):
        type("Forged", (ValidatedCatalog,), {})
    with pytest.raises(AttributeError):
        catalog._seeds = ()
    with pytest.raises(AttributeError):
        del catalog._seeds
    assert [s.path for s in catalog] == [EQUIPMENT, FIRE] and len(catalog) == 2
    assert repr(catalog) == f"ValidatedCatalog({[EQUIPMENT, FIRE]!r})"


def test_lookup_index_cannot_drift_from_the_seeds() -> None:
    # Regression: the index was a plain dict, so clearing it made find() miss seeds
    # that `seeds` and len() still reported.
    catalog = load_seed_catalog(REPO_SCENARIOS)
    index: Any = catalog._by_identity
    with pytest.raises(AttributeError):
        index.clear()
    with pytest.raises(TypeError):
        index[(SMOKE_IN_ROOM, "sensor_and_staff_reports")] = None
    with pytest.raises(TypeError):
        del index[(SMOKE_IN_ROOM, "sensor_and_staff_reports")]
    for seed in catalog:
        assert catalog.find(seed.base.scenario_id, seed.base.scenario_input_id) is seed
    assert catalog.input_ids(SMOKE_IN_ROOM) == [REPORTS_WITH_COPIES, "sensor_and_staff_reports"]


def test_catalog_copy_shares_checked_data_and_rejects_pickle() -> None:
    catalog = load_seed_catalog(REPO_SCENARIOS)
    assert copy.copy(catalog) is catalog and copy.deepcopy(catalog) is catalog
    with pytest.raises(TypeError):
        pickle.dumps(catalog)  # unpickling would rebuild it without validation


@pytest.mark.parametrize("forged", [
    pytest.param(lambda catalog: catalog.seeds, id="tuple-of-validated-seeds"),
    pytest.param(lambda catalog: list(catalog), id="list-of-seeds"),
    pytest.param(lambda catalog: (), id="empty-tuple"),
])
def test_coverage_report_rejects_unchecked_input(forged: Callable[[Any], object]) -> None:
    with pytest.raises(TypeError):
        coverage_matrix(forged(load_seed_catalog(REPO_SCENARIOS)))


def test_failed_reload_keeps_open_catalog_unchanged(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    catalog = load_seed_catalog(root)
    write("fire/notes.txt", "draft")(root)
    with pytest.raises(SeedCatalogError):
        load_seed_catalog(root)
    assert [s.path for s in catalog] == [EQUIPMENT, FIRE]


# --- command-line validation --------------------------------------------------------


def test_cli_reports_valid_catalog_and_full_coverage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(REPO_SCENARIOS), "--select", "smoke_in_room=sensor_and_staff_reports",
                 "--select", "air_handler_fan_fault=sensor_and_staff_reports"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["seeds"] == [EQUIPMENT, FIRE]
    assert report["uncovered_cells"] == []
    assert len(report["coverage"]) == 12


def test_cli_fails_on_invalid_catalog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    write("fire/notes.txt", "draft")(root)
    assert main([str(root)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "valid": False,
        "problems": [{"path": "fire/notes.txt", "code": "UNEXPECTED_FILE", "detail": {}}],
    }


def test_cli_lists_uncovered_cells(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    (root / EQUIPMENT).unlink()
    assert main([str(root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["uncovered_cells"] == [
        {"family": "equipment_utility", "condition": condition} for condition in EVIDENCE_VARIANTS
    ]


def test_cli_report_is_ascii_for_any_console(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    edit(FIRE, lambda d: d["events"][0]["evidence_input"].update(payload={"v": 2**53}))(root)
    assert main([str(root)]) == 1
    out = capsys.readouterr().out
    assert out.isascii()
    assert "\\u00b1" in out  # the "±" of the unsafe-integer message is escaped, not lost
    problem = json.loads(out)["problems"][0]
    assert problem["code"] == "INVALID_ARTIFACT"
    assert problem["detail"]["code"] == UNSAFE_INTEGER


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_cli_reports_io_failures_as_json_with_exit_3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[OSError],
) -> None:
    root = copy_seeds(tmp_path / "scenarios")

    def unreadable(self: Path) -> bytes:
        raise error(f"cannot read {self}")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    assert main([str(root)]) == 3
    out = capsys.readouterr().out
    assert json.loads(out) == {
        "valid": False,
        "error": {"code": "CATALOG_IO_ERROR", "error_type": error.__name__},
    }
    assert str(tmp_path) not in out  # the exception message (with its path) is not printed


@pytest.mark.parametrize("argv", [[], ["a", "b"], ["does-not-exist"]])
def test_cli_usage_errors(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
    assert "usage:" in capsys.readouterr().err


def test_symlink_as_catalog_root_is_rejected(tmp_path: Path) -> None:
    real = copy_seeds(tmp_path / "real")
    (tmp_path / "linked-root").symlink_to(real)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(tmp_path / "linked-root")
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "SYMLINK_NOT_ALLOWED")]


def test_broken_symlink_root_is_a_link_not_a_missing_root(tmp_path: Path) -> None:
    (tmp_path / "linked-root").symlink_to(tmp_path / "gone")
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(tmp_path / "linked-root")
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "SYMLINK_NOT_ALLOWED")]
