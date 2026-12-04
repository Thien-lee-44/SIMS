"""Check source data and generated case variants."""

import dataclasses
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import httpx
import pytest

from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.ingestion.evidence_api_client import ScenarioEvidenceApiClient
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.main import create_app
from incident_platform.scenario.case_sets import (
    ADDED_CASES,
    CASE_SETS,
    EXTENDED_CASE_SET,
    REPORTS_WITH_COPIES,
    STANDARD_CASE_SET,
    STANDARD_SOURCE_CASES,
    select_case_set,
)
from incident_platform.scenario.catalog import (
    ScenarioInputSelectionError,
    coverage_matrix,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.scenario.validate import main
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

ROOT = Path(__file__).resolve().parents[4]
SCENARIOS = ROOT / "scenarios"
HISTORY = load_seed_catalog(SCENARIOS)
CHECK_CASES = select_case_set(HISTORY, name=EXTENDED_CASE_SET)
SOURCE_BYTE_HASHES = {
    "weak_cooling": "65d738692dbeb1b8f8b29b10768567fc76d65fa7e771e64d5bf0999b9c2dfb31",
    "power_and_cooling_faults": "e11282e70655c1fcc4efb6267c0081fc170c1e290fc4051029c11c3a6c36b105",
    "backup_power_fault": "8e82d21ebad5c600682c8d27b7c6b118531324a1e7fa434a984941fb3178f00c",
    "smoke_in_corridor": "c16c5b45e2bb397efe2d22910d7dba2630bf7f8b0481508c2ac1599b98ffeed5",
    "smoke_in_several_areas": "524f76c40d3ac909dbd1ba7c53d7e2b0f25e320f66a7fcdabfbd886bb7dfa46f",
    "smoke_near_power_panel": "db6e79c99dad7bad1668733c42893803d5ee7f58ed0a1efab686a2134acdcc57",
}


def test_opt_in_release_keeps_original_two_base_selection() -> None:
    old = select_case_set(HISTORY, name=STANDARD_CASE_SET)
    assert tuple(seed.path for seed in old) == tuple(
        seed.path for seed in select_scenario_inputs(HISTORY, STANDARD_SOURCE_CASES)
    )
    assert len(old) == 2 and len(CHECK_CASES) == 8 and len(HISTORY) == 10
    assert sum(map(len, coverage_matrix(old).values())) == 12
    assert sum(map(len, coverage_matrix(CHECK_CASES).values())) == 48
    assert all(len(ids) == 4 for ids in coverage_matrix(CHECK_CASES).values())
    for family in ("fire_smoke", "equipment_utility"):
        assert Counter(
            seed.base.difficulty for seed in CHECK_CASES if family in seed.base.incident_families
        ) == {"simple": 2, "medium": 1, "complex": 1}
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_INPUT_SELECTION_REQUIRED"):
        coverage_matrix(HISTORY)
    with pytest.raises(TypeError):
        select_case_set(HISTORY)
    with pytest.raises(TypeError):
        CASE_SETS[EXTENDED_CASE_SET] = STANDARD_SOURCE_CASES


@pytest.mark.parametrize("release_id", ["latest", "unlisted_case_set", "evaluation", ""])
def test_unknown_named_release_never_falls_back(release_id: str) -> None:
    with pytest.raises(ScenarioInputSelectionError, match="CASE_SET_NOT_FOUND"):
        select_case_set(HISTORY, name=release_id)


@pytest.mark.parametrize("case", ["missing", "evaluation", "wrong_record_kind"])
def test_release_rejects_missing_or_incompatible_source(tmp_path: Path, case: str) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(SCENARIOS, root)
    target = root / "fire/smoke_near_power_panel/reports_with_copies.json"
    if case == "missing":
        target.unlink()
    else:
        doc = json.loads(target.read_bytes())
        if case == "evaluation":
            doc["split"] = "evaluation"
        else:
            # Use a valid source from another case set to check the selection rule.
            doc = json.loads((SCENARIOS / "fire/smoke_in_room/sensor_and_staff_reports.json").read_bytes())
            doc["scenario_id"] = "smoke_near_power_panel"
            doc["scenario_input_id"] = REPORTS_WITH_COPIES
        target.write_text(json.dumps(doc))
    with pytest.raises(ScenarioInputSelectionError):
        select_case_set(load_seed_catalog(root), name=EXTENDED_CASE_SET)


def test_cli_selection_is_explicit_and_cannot_mix_modes(capsys: pytest.CaptureFixture[str]) -> None:
    for name, count in (
        (STANDARD_CASE_SET, 2), (EXTENDED_CASE_SET, 8),
    ):
        assert main([str(SCENARIOS), "--case-set", name]) == 0
        report = json.loads(capsys.readouterr().out)
        assert len(report["seeds"]) == count
    assert main([str(SCENARIOS), "--case-set", "latest"]) == 1
    capsys.readouterr()
    assert (
        main(
            [
                str(SCENARIOS),
                "--case-set",
                EXTENDED_CASE_SET,
                "--select",
                "smoke_in_room=sensor_and_staff_reports",
            ]
        )
        == 2
    )


@pytest.mark.parametrize("identity", ADDED_CASES, ids=lambda identity: identity[0])
def test_case_reports_match_the_building_map(
    identity: tuple[str, str],
) -> None:
    seed = HISTORY.find(*identity)
    assert seed is not None
    base = seed.base
    assert (
        sha256((SCENARIOS / seed.file_path).read_bytes()).hexdigest()
        == SOURCE_BYTE_HASHES[base.scenario_id]
    )
    assert len(base.events) == {"simple": 3, "medium": 4, "complex": 6}[base.difficulty]
    assert hasattr(base.variants.duplicate, "inject") and base.split == "sample"
    building_map = load_dt_map_json((ROOT / "digital_twin/seed/campus_buildings.json").read_bytes())
    entities = {e.entity_id for e in building_map.entities}
    locations: dict[str, set[str]] = {}
    for relation in building_map.relations:
        if relation.kind == "located_in":
            locations.setdefault(relation.from_entity_id, set()).add(relation.to_entity_id)
    evidence = tuple(e.evidence_input for e in base.events) + base.reserve_evidence
    # Each report points to its sample source.
    for item in evidence:
        assert set(item.entity_refs) <= entities
        assert item.raw_ref.startswith(f"sample:{base.scenario_id}/")
        assert item.processing_steps[0].operation == "write_sample_report"
        payload = item.payload
        assert payload["sample_report"] is True
        subject, location = payload["reported_entity_id"], payload["reported_location_id"]
        assert subject in entities and location in entities
        if subject in locations:
            assert location in locations[subject]
        assert not {
            "evidence_variant",
            "expected_answer",
            "expected_decision",
            "review_status",
            "operator_grant",
        } & set(payload)
    assert (
        base.events[0].evidence_input.observed_offset_ms
        == base.events[1].evidence_input.observed_offset_ms
        == 0
    )
    for item in base.reserve_evidence:
        # Reports state observations, not expected conflict/age/relevance claim checks.
        observation = str(item.payload["observation"])
        assert not any(
            phrase in observation
            for phrase in (
                "disagreement is unresolved",
                "does not establish current conditions",
                "contains no observation of the primary incident",
                "primary reported condition",
            )
        )


@pytest.mark.parametrize("identity", ADDED_CASES, ids=lambda identity: identity[0])
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
def test_same_case_delivers_the_same_evidence_without_test_labels(
    identity: tuple[str, str], variant: str
) -> None:
    seed = HISTORY.find(*identity)
    assert seed is not None
    # Registered variant type, not a runtime substitute or modified generator.
    generated = generate_variant(seed.base, variant)
    assert generated == generate_variant(seed.base, variant)
    instance = generated.instance
    expected_delta = {
        "clean": 0,
        "missing": -1,
        "delayed": 0,
        "duplicate": 1,
        "conflicting": 1,
        "stale_irrelevant": 2,
    }
    assert len(instance.events) == len(seed.base.events) + expected_delta[variant]
    delivered = {event.evidence_input.evidence_id: event for event in instance.events}
    originals = {event.evidence_input.evidence_id: event for event in seed.base.events}
    for evidence_id in originals.keys() & delivered.keys():
        assert delivered[evidence_id].evidence_input == originals[evidence_id].evidence_input
    if variant == "duplicate":
        rule = seed.base.variants.duplicate.inject[0]
        original = delivered[rule.duplicates_evidence_id].evidence_input.model_dump()
        copied = delivered[rule.evidence_id].evidence_input.model_dump()
        original.pop("evidence_id")
        copied.pop("evidence_id")
        assert original == copied
    loaded = select_scenario_run(CHECK_CASES, *identity, variant)
    config = ReplayConfig(datetime(2026, 10, 25, tzinfo=UTC), "unpaced")
    submissions = build_submissions(loaded, config, "generated-case")
    assert len(submissions) == len(instance.events)
    test_fields = {
        "evidence_variant", "scenario_instance_id", "expected_changes", "answer_key", "difficulty", "split",
    }
    assert test_fields.isdisjoint(f.name for f in dataclasses.fields(submissions[0]))


@pytest.mark.parametrize("identity", ADDED_CASES, ids=lambda identity: identity[0])
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_each_new_instance_replays_through_existing_ingestion_api(
    identity: tuple[str, str], variant: str
) -> None:
    store = InMemoryEvidenceStore()
    app = create_app(EvidenceIngestionService(store).ingest, enable_scenario_ingestion=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        record = await run_scenario(
            CHECK_CASES,
            RunRequest(*identity, variant),
            ScenarioEvidenceApiClient(client, deadline_seconds=5),
            ReplayConfig(datetime(2026, 10, 25, tzinfo=UTC), "unpaced"),
            new_run_id=lambda: "test-case-evidence-delivery",
        )
    expected = generate_variant(HISTORY.find(*identity).base, variant).instance
    assert record.execution_status == RUN_COMPLETED and record.failure_class is None
    assert len(record.outcomes) == record.planned_event_count == len(expected.events)
    assert all(outcome.result.status == "accepted" for outcome in record.outcomes)
    assert len(store.accepted) == len(expected.events)
