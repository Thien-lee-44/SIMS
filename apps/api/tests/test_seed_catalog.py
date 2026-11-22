"""Seed catalog and the 2 × 6 family-condition coverage matrix (#32)."""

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

from incident_platform.scenario.catalog import (
    SeedCatalogError,
    SeedScenario,
    ValidatedCatalog,
    coverage_matrix,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.loader import dump_scenario, parse_scenario
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.scenario.validate import main
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, VariantOracle, generate_variant

REPO_SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios"
FIRE = "fire/fire-smoke-room-01/r1.json"
EQUIPMENT = "equipment/equipment-ahu-fan-fault-01/r1.json"


@pytest.fixture(scope="module")
def seeds() -> dict[str, SeedScenario]:
    catalog = load_seed_catalog(REPO_SCENARIOS)
    release = select_catalog_release(catalog, (
        ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
    ))
    return {seed.path: seed for seed in release}


# --- the committed seed catalog ------------------------------------------------------


def test_catalog_holds_one_valid_seed_per_family(seeds: dict[str, SeedScenario]) -> None:
    assert sorted(seeds) == [EQUIPMENT, FIRE]
    assert seeds[FIRE].base.incident_families == ("fire_smoke",)
    assert seeds[EQUIPMENT].base.incident_families == ("equipment_utility",)


def test_every_matrix_cell_is_covered(seeds: dict[str, SeedScenario]) -> None:
    matrix = coverage_matrix(select_catalog_release(load_seed_catalog(REPO_SCENARIOS), (
        ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
    )))
    assert len(matrix) == 12
    assert {cell: ids for cell, ids in matrix.items() if not ids} == {}
    assert matrix[("fire_smoke", "conflicting")] == ("fire-smoke-room-01.conflicting",)
    assert matrix[("equipment_utility", "delayed")] == ("equipment-ahu-fan-fault-01.delayed",)


def test_matrix_ids_are_the_generated_instance_ids(seeds: dict[str, SeedScenario]) -> None:
    # The matrix derives IDs instead of generating; they must name the real instances.
    matrix = coverage_matrix(select_catalog_release(load_seed_catalog(REPO_SCENARIOS), (
        ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
    )))
    for seed in seeds.values():
        for condition in EVIDENCE_VARIANTS:
            generated = generate_variant(seed.base, condition).instance.scenario_instance_id
            for family in seed.base.incident_families:
                assert generated in matrix[(family, condition)]


# Explicit expected outcome of every cell: delivery order (event_id, received offset)
# and the oracle derived from the seed's rule.
Timeline = list[tuple[str, int]]
EXPECTED: dict[tuple[str, EvidenceVariant], tuple[Timeline, VariantOracle]] = {
    (FIRE, "clean"): (
        [("evt-001", 2000), ("evt-002", 5000), ("evt-003", 20000), ("evt-004", 120000)],
        VariantOracle("clean"),
    ),
    (FIRE, "missing"): (
        [("evt-001", 2000), ("evt-003", 20000), ("evt-004", 120000)],
        VariantOracle("missing", omitted_evidence_ids=("ev-hd-201-high",)),
    ),
    (FIRE, "delayed"): (
        [("evt-001", 2000), ("evt-002", 5000), ("evt-004", 120000), ("evt-003", 200000)],
        VariantOracle("delayed", delayed_evidence=(("ev-cam-2f-03-smoke", 180000),)),
    ),
    (FIRE, "duplicate"): (
        [("evt-001", 2000), ("evt-001.dup1", 3000), ("evt-002", 5000), ("evt-003", 20000),
         ("evt-001.dup2", 32000), ("evt-004", 120000)],
        VariantOracle("duplicate", redelivery_events=(
            ("evt-001.dup1", "ev-sd-201-alarm"), ("evt-001.dup2", "ev-sd-201-alarm"))),
    ),
    (FIRE, "conflicting"): (
        [("evt-001", 2000), ("evt-002", 5000), ("evt-003", 20000), ("evt-c01", 110000),
         ("evt-004", 120000)],
        VariantOracle("conflicting", unresolved_conflicts=(
            ("ev-report-guard-02-clear",
             ("ev-sd-201-alarm", "ev-hd-201-high", "ev-cam-2f-03-smoke", "ev-report-guard-01")),
        )),
    ),
    (FIRE, "stale_irrelevant"): (
        [("evt-001", 2000), ("evt-002", 5000), ("evt-s01", 8000), ("evt-003", 20000),
         ("evt-s02", 60000), ("evt-004", 120000)],
        VariantOracle("stale_irrelevant", flagged_evidence=(
            ("ev-sd-201-test-alarm", "stale"), ("ev-report-ahu-5-filter", "irrelevant"))),
    ),
    (EQUIPMENT, "clean"): (
        [("evt-001", 1000), ("evt-002", 121000), ("evt-003", 240000), ("evt-004", 420000)],
        VariantOracle("clean"),
    ),
    (EQUIPMENT, "missing"): (
        [("evt-001", 1000), ("evt-002", 121000), ("evt-003", 240000)],
        VariantOracle("missing", omitted_evidence_ids=("ev-report-tech-01",)),
    ),
    (EQUIPMENT, "delayed"): (
        [("evt-002", 121000), ("evt-003", 240000), ("evt-001", 301000), ("evt-004", 420000)],
        VariantOracle("delayed", delayed_evidence=(("ev-ahu-3-fan-fault", 300000),)),
    ),
    (EQUIPMENT, "duplicate"): (
        [("evt-001", 1000), ("evt-001.dup1", 61000), ("evt-002", 121000), ("evt-003", 240000),
         ("evt-004", 420000)],
        VariantOracle("duplicate", redelivery_events=(("evt-001.dup1", "ev-ahu-3-fan-fault"),)),
    ),
    (EQUIPMENT, "conflicting"): (
        [("evt-001", 1000), ("evt-c01", 70000), ("evt-002", 121000), ("evt-003", 240000),
         ("evt-004", 420000)],
        VariantOracle("conflicting", unresolved_conflicts=(
            ("ev-ahu-3-airflow-normal", ("ev-ahu-3-fan-fault", "ev-report-tech-01")),)),
    ),
    (EQUIPMENT, "stale_irrelevant"): (
        [("evt-001", 1000), ("evt-s01", 5000), ("evt-002", 121000), ("evt-s02", 150000),
         ("evt-003", 240000), ("evt-004", 420000)],
        VariantOracle("stale_irrelevant", flagged_evidence=(
            ("ev-ts-301-temp-yesterday", "stale"), ("ev-report-lobby-light", "irrelevant"))),
    ),
}
CELLS = [(seed, condition) for seed in (FIRE, EQUIPMENT) for condition in EVIDENCE_VARIANTS]


def test_expected_outcomes_cover_exactly_the_matrix() -> None:
    assert sorted(EXPECTED) == sorted(CELLS)


@pytest.mark.parametrize(("seed_path", "condition"), CELLS)
def test_cell_expected_outcome(
    seeds: dict[str, SeedScenario], seed_path: str, condition: EvidenceVariant
) -> None:
    variant = generate_variant(seeds[seed_path].base, condition)
    timeline, oracle = EXPECTED[(seed_path, condition)]
    assert [(e.event_id, e.received_offset_ms) for e in variant.instance.events] == timeline
    assert variant.oracle == oracle


@pytest.mark.parametrize(("seed_path", "condition"), CELLS)
def test_cell_instance_is_canonical_and_keeps_provenance(
    seeds: dict[str, SeedScenario], seed_path: str, condition: EvidenceVariant
) -> None:
    base = seeds[seed_path].base
    instance = generate_variant(base, condition).instance
    assert parse_scenario(json.loads(json.dumps(dump_scenario(instance)))) == instance
    authored = {e.evidence_input.evidence_id: e.evidence_input for e in base.events}
    authored |= {e.evidence_id: e for e in base.reserve_evidence}
    for event in instance.events:
        evidence = event.evidence_input
        assert evidence.identity_content() == authored[evidence.evidence_id].identity_content()
        assert evidence.observed_offset_ms <= event.received_offset_ms


# Published seed versions are immutable: a content change needs a new
# <scenario_version>.json, after which its digest is added here. The digest is a
# drift check over sorted-key JSON, not the PLAN-04 canonical hash.
PUBLISHED_SEED_DIGESTS = {
    "equipment/equipment-cooling-degradation-01/r1.json": "5c717c1faa1a1f0eada1472d6d15b5940b57968bb1de7b12724cb6823c7bb34e",
    "equipment/equipment-coupled-power-cooling-01/r1.json": "03e1757cd527a24256b5ae557ea111412feded5507ca052fd6aef0d766352a0b",
    "equipment/equipment-ups-power-01/r1.json": "62c68744bf47ece984cc7223163b086ea997ac12b251c4d798f4cfb10c17d313",
    "fire/fire-corridor-smoke-01/r1.json": "a0f1db92128710cb01da4091f272db5f56bb96edc5f6cae9c8674c2dfffdffeb",
    "fire/fire-multiarea-smoke-01/r1.json": "c122072277734a618367c7c1def30fc2c8a36628532ce8b1c2057fc7a7e1a8c1",
    "fire/fire-panel-smoke-01/r1.json": "ee6f664292c4889b70e6c800e348d8e7e0f06804a3b24f18082453564217512d",

    "equipment/equipment-ahu-fan-fault-01/r2.json": "0b4ccf6f90d044be229ab316bf7423112ed6bd24acbe15df7e9c755446a777d7",
    "fire/fire-smoke-room-01/r2.json": "62e65b131dd8725006eac3e4a049fe12e61ae06d0d942a93f8733b3e14637a62",

    EQUIPMENT: "61dcfa9aa8a19d00f02702eddccff607134cee51189a5b761aa65513b42cedb2",
    FIRE: "009cc2da67c01ba163ec3c17be0e312624232b14cdac713d35466a745fd81551",
}


def test_published_seed_versions_are_not_edited() -> None:
    digests = {}
    for path in sorted(REPO_SCENARIOS.rglob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        text = json.dumps(document, sort_keys=True, separators=(",", ":"))
        digests[path.relative_to(REPO_SCENARIOS).as_posix()] = sha256(text.encode()).hexdigest()
    assert digests == PUBLISHED_SEED_DIGESTS


def test_catalog_generation_is_repeatable() -> None:
    first, second = load_seed_catalog(REPO_SCENARIOS), load_seed_catalog(REPO_SCENARIOS)
    assert [s.path for s in first] == [s.path for s in second]
    for a, b in zip(first, second, strict=True):
        for condition in EVIDENCE_VARIANTS:
            assert dump_scenario(generate_variant(a.base, condition).instance) == dump_scenario(
                generate_variant(b.base, condition).instance
            )


@pytest.mark.parametrize("seed_path", [FIRE, EQUIPMENT])
def test_oracle_references_match_delivered_evidence(
    seeds: dict[str, SeedScenario], seed_path: str
) -> None:
    base = seeds[seed_path].base

    def delivered(condition: EvidenceVariant) -> set[str]:
        events = generate_variant(base, condition).instance.events
        return {e.evidence_input.evidence_id for e in events}

    clean = delivered("clean")
    missing = generate_variant(base, "missing").oracle.omitted_evidence_ids
    assert set(missing) <= clean
    assert not set(missing) & delivered("missing")

    conflicting = generate_variant(base, "conflicting").oracle.unresolved_conflicts
    for evidence_id, others in conflicting:
        assert {evidence_id, *others} <= delivered("conflicting")

    flagged = generate_variant(base, "stale_irrelevant").oracle.flagged_evidence
    assert {evidence_id for evidence_id, _ in flagged} <= delivered("stale_irrelevant") - clean
    assert {flag for _, flag in flagged} == {"stale", "irrelevant"}


def test_combined_scenario_covers_both_families(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    (root / EQUIPMENT).unlink()
    edit(FIRE, lambda d: d.update(incident_families=["fire_smoke", "equipment_utility"]))(root)
    matrix = coverage_matrix(load_seed_catalog(root))
    assert all(ids == (f"fire-smoke-room-01.{c}",) for (_, c), ids in matrix.items())


@pytest.mark.parametrize("seed_path", [FIRE, EQUIPMENT])
def test_delayed_cell_keeps_observed_time(
    seeds: dict[str, SeedScenario], seed_path: str
) -> None:
    base = seeds[seed_path].base
    clean = {e.evidence_input.evidence_id: e for e in base.events}
    variant = generate_variant(base, "delayed")
    for evidence_id, delay_ms in variant.oracle.delayed_evidence:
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
    # These boundary tests intentionally operate on the original two-source corpus.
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
    edit(FIRE, lambda d: d.update(incident_families=["fire_smoke", "equipment_utility"]))(root)
    target = root / "equipment/fire-smoke-room-01/r1.json"
    target.parent.mkdir(parents=True)
    shutil.copy(root / FIRE, target)


def _first_violation(problem: dict[str, Any]) -> str:
    detail = problem["detail"]
    return str(detail["violations"][0]["code"] if "violations" in detail else detail["code"])


CATALOG_CASES: list[tuple[str, Callable[[Path], None], Problems]] = [
    ("id-differs-from-path", move(FIRE, "fire/fire-smoke-room-99/r1.json"),
     [("fire/fire-smoke-room-99/r1.json", "PATH_IDENTITY_MISMATCH")]),
    ("version-differs-from-path", move(FIRE, "fire/fire-smoke-room-01/r2.json"),
     [("fire/fire-smoke-room-01/r2.json", "PATH_IDENTITY_MISMATCH")]),
    ("extra-nesting", move(FIRE, "fire/fire-smoke-room-01/old/r1.json"),
     [("fire/fire-smoke-room-01/old/r1.json", "PATH_IDENTITY_MISMATCH")]),
    ("unknown-family-directory", move(FIRE, "water/fire-smoke-room-01/r1.json"),
     [("water/fire-smoke-room-01/r1.json", "UNKNOWN_FAMILY_DIRECTORY")]),
    ("seed-in-wrong-family", move(EQUIPMENT, "fire/equipment-ahu-fan-fault-01/r1.json"),
     [("fire/equipment-ahu-fan-fault-01/r1.json", "FAMILY_DIRECTORY_MISMATCH")]),
    ("one-id-two-families", _both_families,
     [("equipment/fire-smoke-room-01/r1.json", "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
      (FIRE, "SCENARIO_ID_IN_SEVERAL_FAMILIES")]),
    ("unexpected-file", write("fire/notes.txt", "draft"), [("fire/notes.txt", "UNEXPECTED_FILE")]),
    ("invalid-json", write(FIRE, "{"), [(FIRE, "INVALID_ARTIFACT")]),
    ("upper-case-extension", move(FIRE, "fire/fire-smoke-room-01/r1.JSON"),
     [("fire/fire-smoke-room-01/r1.JSON", "UNEXPECTED_FILE")]),
    ("file-at-root", move(FIRE, "r1.json"), [("r1.json", "UNKNOWN_FAMILY_DIRECTORY")]),
    ("seed-directly-in-family", move(FIRE, "fire/r1.json"),
     [("fire/r1.json", "PATH_IDENTITY_MISMATCH")]),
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
    ("reference-unknown-evidence", lambda d: d["variants"]["missing"].update(omit=["ev-nope"]),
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
     "UNSAFE_INTEGER"),
    ("order-received-decreases", lambda d: d["events"][1].update(received_offset_ms=1999),
     "EVENTS_OUT_OF_ORDER"),
    ("order-sequence-gap", lambda d: d["events"][3].update(sequence=5), "SEQUENCE_NOT_CONTIGUOUS"),
    ("provenance-empty", lambda d: d["events"][0]["evidence_input"].update(provenance=[]),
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
        ("equipment/readme.md", "UNEXPECTED_FILE"),
        (FIRE, "INVALID_ARTIFACT"),
    ]


def test_gitkeep_anywhere_is_ignored(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    write("fire/fire-smoke-room-01/.gitkeep", "")(root)
    assert [s.path for s in load_seed_catalog(root)] == [EQUIPMENT, FIRE]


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
        ("equipment/aa-notes.txt", "UNEXPECTED_FILE"),
        ("equipment/fire-smoke-room-01/r1.json", "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
        (FIRE, "SCENARIO_ID_IN_SEVERAL_FAMILIES"),
        ("fire/zz-notes.txt", "UNEXPECTED_FILE"),
    ]


def _link_or_skip(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:  # e.g. Windows without symlink privilege
        pytest.skip(f"cannot create symlinks here: {exc}")


def test_symlink_to_a_file_outside_the_root_is_reported_not_read(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    outside = tmp_path / "outside.json"
    outside.write_text("{", encoding="utf-8")  # would be INVALID_ARTIFACT if it were read
    _link_or_skip(outside, root / "fire/fire-smoke-room-01/r2.json")
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/fire-smoke-room-01/r2.json", "SYMLINK_NOT_ALLOWED")
    ]


def test_symlink_inside_the_root_and_broken_symlinks_are_reported(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    _link_or_skip(root / FIRE, root / "fire/fire-smoke-room-01/r9.json")
    _link_or_skip(tmp_path / "missing.json", root / "equipment/broken.json")
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("equipment/broken.json", "SYMLINK_NOT_ALLOWED"),
        ("fire/fire-smoke-room-01/r9.json", "SYMLINK_NOT_ALLOWED"),
    ]


def test_symlinked_directory_is_reported_and_not_entered(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "r1.json").write_text("{", encoding="utf-8")
    _link_or_skip(outside, root / "fire/linked-dir", directory=True)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/linked-dir", "SYMLINK_NOT_ALLOWED")
    ]


def test_windows_junction_is_reported_and_not_entered(tmp_path: Path) -> None:
    winapi = pytest.importorskip("_winapi")  # junctions need no privilege, unlike symlinks
    root = copy_seeds(tmp_path / "scenarios")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "r1.json").write_text("{", encoding="utf-8")
    winapi.CreateJunction(str(outside), str(root / "fire" / "junction-dir"))
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/junction-dir", "SYMLINK_NOT_ALLOWED")
    ]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need a POSIX system")
def test_named_pipe_is_reported_and_never_opened(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    os.mkfifo(root / "fire" / "pipe.json")  # opening it for reading would block
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(root)
    assert [(p.path, p.code) for p in caught.value.problems] == [
        ("fire/pipe.json", "UNEXPECTED_FILE")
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


# --- the validated snapshot ---------------------------------------------------------


def test_only_the_loader_creates_a_validated_catalog() -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS).seeds
    with pytest.raises(TypeError):
        ValidatedCatalog(seeds)  # a hand-built collection cannot pass as validated
    with pytest.raises(TypeError):
        ValidatedCatalog(seeds, _token=object())


def test_validated_catalog_cannot_be_subclassed_or_changed() -> None:
    catalog = select_catalog_release(load_seed_catalog(REPO_SCENARIOS), (
        ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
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
        index[("fire-smoke-room-01", "r1")] = None
    with pytest.raises(TypeError):
        del index[("fire-smoke-room-01", "r1")]
    for seed in catalog:
        assert catalog.find(seed.base.scenario_id, seed.base.scenario_version) is seed
    assert catalog.versions("fire-smoke-room-01") == ["r1", "r2"]


def test_copies_are_the_snapshot_and_pickling_is_refused() -> None:
    catalog = load_seed_catalog(REPO_SCENARIOS)
    assert copy.copy(catalog) is catalog and copy.deepcopy(catalog) is catalog
    with pytest.raises(TypeError):
        pickle.dumps(catalog)  # unpickling would rebuild it without validation


@pytest.mark.parametrize("forged", [
    pytest.param(lambda catalog: catalog.seeds, id="tuple-of-validated-seeds"),
    pytest.param(lambda catalog: list(catalog), id="list-of-seeds"),
    pytest.param(lambda catalog: (), id="empty-tuple"),
])
def test_coverage_matrix_needs_a_validated_snapshot(forged: Callable[[Any], object]) -> None:
    with pytest.raises(TypeError):
        coverage_matrix(forged(load_seed_catalog(REPO_SCENARIOS)))


def test_failed_reload_leaves_the_snapshot_in_use_unchanged(tmp_path: Path) -> None:
    root = copy_seeds(tmp_path / "scenarios")
    catalog = load_seed_catalog(root)
    write("fire/notes.txt", "draft")(root)
    with pytest.raises(SeedCatalogError):
        load_seed_catalog(root)
    assert [s.path for s in catalog] == [EQUIPMENT, FIRE]


# --- command-line validation --------------------------------------------------------


def test_cli_reports_valid_catalog_and_full_coverage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(REPO_SCENARIOS), "--select", "fire-smoke-room-01=r1",
                 "--select", "equipment-ahu-fan-fault-01=r1"]) == 0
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
    assert problem["detail"]["code"] == "UNSAFE_INTEGER"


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


def test_junction_as_catalog_root_is_rejected(tmp_path: Path) -> None:
    winapi = pytest.importorskip("_winapi")
    real = copy_seeds(tmp_path / "real")
    winapi.CreateJunction(str(real), str(tmp_path / "linked-root"))
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(tmp_path / "linked-root")
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "SYMLINK_NOT_ALLOWED")]


def test_symlink_as_catalog_root_is_rejected(tmp_path: Path) -> None:
    real = copy_seeds(tmp_path / "real")
    _link_or_skip(real, tmp_path / "linked-root", directory=True)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(tmp_path / "linked-root")
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "SYMLINK_NOT_ALLOWED")]


def test_broken_symlink_root_is_a_link_not_a_missing_root(tmp_path: Path) -> None:
    _link_or_skip(tmp_path / "gone", tmp_path / "linked-root", directory=True)
    with pytest.raises(SeedCatalogError) as caught:
        load_seed_catalog(tmp_path / "linked-root")
    assert [(p.path, p.code) for p in caught.value.problems] == [(".", "SYMLINK_NOT_ALLOWED")]
