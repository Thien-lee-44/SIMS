"""ADR 0011 exact-copy generation, immutable legacy inputs and release selection."""

import copy
import json
import pickle
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.evaluation import load_development_gold_package
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    SeedCatalogError,
    ValidatedCatalog,
    coverage_matrix,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
    parse_scenario_base,
)
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.scenario.validate import main
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    DuplicateVariantOracleV2,
    ScenarioBase,
    ScenarioBaseV2,
    generate_variant,
)

REPO = Path(__file__).resolve().parents[3]
BASES = (
    ("fire", "fire-smoke-room-01", "ev-sd-201-alarm", 2000, 3000),
    ("equipment", "equipment-ahu-fan-fault-01", "ev-ahu-3-fan-fault", 1000, 61000),
)
# Mutations intentionally replace arbitrary wire fields to test validation failures.
Document = dict[str, Any]


def r2_document() -> Document:
    return json.loads((REPO / "scenarios/fire/fire-smoke-room-01/r2.json").read_text("utf-8"))


def release(revision: str) -> ValidatedCatalog:
    return select_catalog_release(load_seed_catalog(REPO / "scenarios"), tuple(
        (scenario_id, revision) for _, scenario_id, *_ in BASES
    ))


@pytest.mark.parametrize("version,model", [("r1", ScenarioBase), ("r2", ScenarioBaseV2)])
def test_exact_base_models_and_readers(version: str, model: type[ScenarioBase | ScenarioBaseV2]) -> None:
    path = REPO / "scenarios/fire/fire-smoke-room-01" / f"{version}.json"
    parsed = load_scenario_base_json(path.read_bytes())
    assert type(parsed) is model
    document = json.loads(path.read_text("utf-8"))
    other = ScenarioBaseV2 if model is ScenarioBase else ScenarioBase
    with pytest.raises(ValidationError):
        other.model_validate(document)


@pytest.mark.parametrize("version", ["1.1.0", "2.1.0", "3.0.0"])
def test_no_automatic_minor_or_major_base_read(version: str) -> None:
    document = r2_document()
    document["schema_version"] = version
    with pytest.raises(EnvelopeError):
        parse_scenario_base(document)


@pytest.mark.parametrize("family,scenario_id,original_id,original_ms,copy_ms", BASES)
def test_r2_copy_is_authored_once_and_only_in_duplicate(
    family: str, scenario_id: str, original_id: str, original_ms: int, copy_ms: int,
) -> None:
    catalog = load_seed_catalog(REPO / "scenarios")
    r1 = catalog.find(scenario_id, "r1")
    r2 = catalog.find(scenario_id, "r2")
    assert r1 is not None and r2 is not None
    copy_id = f"{original_id}-copy-01"
    generated = generate_variant(r2.base, "duplicate")
    events = {e.evidence_input.evidence_id: e for e in generated.instance.events}
    assert len(events) == len(generated.instance.events) == len(r2.base.events) + 1 == 5
    assert events[original_id].received_offset_ms == original_ms
    assert events[copy_id].received_offset_ms == copy_ms
    assert events[original_id].evidence_input.identity_content(include_evidence_id=False) == (
        events[copy_id].evidence_input.identity_content(include_evidence_id=False)
    )
    assert isinstance(generated.oracle, DuplicateVariantOracleV2)
    assert generated.oracle.duplicate_pairs == ((copy_id, original_id),)
    assert generated.oracle.redelivery_events == ()
    assert parse_scenario_base(r2.base.model_dump(mode="json", exclude_unset=True)) == r2.base
    wire = dump_scenario(generated.instance)
    assert wire["schema_version"] == "1.0.0"
    assert "duplicates_evidence_id" not in json.dumps(wire)
    assert "duplicate_pairs" not in json.dumps(wire)
    for condition in EVIDENCE_VARIANTS:
        if condition == "duplicate":
            continue
        old = dump_scenario(generate_variant(r1.base, condition).instance)
        new = dump_scenario(generate_variant(r2.base, condition).instance)
        old["scenario_version"] = "r2"
        assert new == old
        assert copy_id not in {e.evidence_input.evidence_id
                               for e in generate_variant(r2.base, condition).instance.events}


@pytest.mark.parametrize("field,value", [
    ("source_id", "other-source"), ("modality", "field_report"),
    ("observed_offset_ms", 1), ("entity_refs", ["other-entity"]),
    ("payload", {"different": True}), ("raw_ref", "raw:different"),
    ("provenance", [{"operation": "different", "producer": "different"}]),
    ("quality", {}),
])
def test_every_nonidentity_copy_field_is_preserved(field: str, value: object) -> None:
    document = r2_document()
    document["reserve_evidence"][-1][field] = value
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert "NON_IDENTICAL_DUPLICATE" in {v.code for v in caught.value.violations}


def test_copy_equality_uses_existing_canonical_values_but_preserves_sequences() -> None:
    document = r2_document()
    original = document["events"][0]["evidence_input"]
    duplicate = document["reserve_evidence"][-1]
    original["entity_refs"] = ["room-201", "sensor-201"]
    duplicate["entity_refs"] = ["sensor-201", "room-201"]
    original["payload"] = {"reading": 1, "zero": 0, "ordered": [True, 2]}
    duplicate["payload"] = {"ordered": [True, 2.0], "zero": -0.0, "reading": 1.0}
    original["provenance"] = [
        {"operation": "capture", "producer": "sensor"},
        {"operation": "normalize", "producer": "adapter"},
    ]
    duplicate["provenance"] = copy.deepcopy(original["provenance"])
    parse_scenario_base(document)
    bad_bool = copy.deepcopy(document)
    bad_bool["reserve_evidence"][-1]["payload"]["reading"] = True
    bad_order = copy.deepcopy(document)
    bad_order["reserve_evidence"][-1]["provenance"].reverse()
    bad_payload_order = copy.deepcopy(document)
    bad_payload_order["reserve_evidence"][-1]["payload"]["ordered"].reverse()
    for invalid in (bad_bool, bad_order, bad_payload_order):
        with pytest.raises(ScenarioValidationError, match="NON_IDENTICAL_DUPLICATE"):
            parse_scenario_base(invalid)


def test_quality_absence_is_not_equal_to_present_empty_quality() -> None:
    document = r2_document()
    del document["events"][0]["evidence_input"]["quality"]
    del document["reserve_evidence"][-1]["quality"]
    parse_scenario_base(document)
    document["reserve_evidence"][-1]["quality"] = {}
    with pytest.raises(ScenarioValidationError, match="NON_IDENTICAL_DUPLICATE"):
        parse_scenario_base(document)


def received_before_observation(document: Document) -> None:
    document["events"][0]["evidence_input"]["observed_offset_ms"] = 100
    document["reserve_evidence"][-1]["observed_offset_ms"] = 100
    document["variants"]["duplicate"]["inject"][0]["received_offset_ms"] = 0


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d["variants"]["duplicate"].update(inject=[]), "too_short"),
    (lambda d: d["variants"]["duplicate"]["inject"].append(
        copy.deepcopy(d["variants"]["duplicate"]["inject"][0])), "too_long"),
    (lambda d: d["variants"]["duplicate"]["inject"][0].update(
        duplicates_evidence_id="unknown"), "UNKNOWN_EVIDENCE_REF"),
    (lambda d: d["variants"]["duplicate"]["inject"][0].update(
        evidence_id="unknown"), "UNKNOWN_EVIDENCE_REF"),
    (lambda d: d["variants"]["duplicate"]["inject"][0].update(
        event_id="evt-001"), "DUPLICATE_EVENT_ID"),
    (received_before_observation, "OBSERVED_AFTER_RECEIVED"),
    (lambda d: d["variants"]["duplicate"].update(redeliver=[]), "extra_forbidden"),
])
def test_invalid_v2_copy_rules_are_structured(
    mutate: Callable[[Document], None], code: str,
) -> None:
    document = r2_document()
    mutate(document)
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert code in {v.code for v in caught.value.violations}


@pytest.mark.parametrize("condition", ["conflicting", "stale_irrelevant"])
def test_v2_copy_cannot_be_reused_by_another_condition(condition: str) -> None:
    document = r2_document()
    copy_id = document["variants"]["duplicate"]["inject"][0]["evidence_id"]
    document["variants"][condition]["inject"][0]["evidence_id"] = copy_id
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert "DUPLICATE_COPY_REUSED" in {v.code for v in caught.value.violations}


def test_active_release_counts_two_bases_and_twelve_instances() -> None:
    history = load_seed_catalog(REPO / "scenarios")
    # History now also retains six opt-in DEV8 bases; this release remains two bases.
    assert len(history) == 10
    with pytest.raises(ReleaseSelectionError, match="RELEASE_SELECTION_REQUIRED"):
        coverage_matrix(history)
    selected = select_catalog_release(history, tuple(
        (scenario_id, "r2") for _, scenario_id, *_ in BASES
    ))
    assert len(selected) == 2 and all(s.base.scenario_version == "r2" for s in selected)
    assert selected.versions("fire-smoke-room-01") == ["r2"]
    assert selected.find("fire-smoke-room-01", "r1") is None
    assert sum(len(ids) for ids in coverage_matrix(selected).values()) == 12
    assert all(len(ids) == 1 for ids in coverage_matrix(selected).values())
    for seed in selected:
        assert seed is history.find(seed.base.scenario_id, seed.base.scenario_version)
    assert copy.copy(selected) is selected and copy.deepcopy(selected) is selected
    with pytest.raises(AttributeError):
        selected._seeds = ()
    with pytest.raises(TypeError):
        pickle.dumps(selected)


@pytest.mark.parametrize("selections,code", [
    ((), "RELEASE_SELECTION_REQUIRED"),
    ((("fire-smoke-room-01", "latest"),), "RELEASE_SCENARIO_NOT_FOUND"),
    ((("unknown", "r2"),), "RELEASE_SCENARIO_NOT_FOUND"),
    ((("fire-smoke-room-01", "r1"), ("fire-smoke-room-01", "r2")),
     "MULTIPLE_BASE_REVISIONS"),
    ((("fire-smoke-room-01", "r2"), ("fire-smoke-room-01", "r2")),
     "MULTIPLE_BASE_REVISIONS"),
])
def test_release_selection_never_chooses_implicitly(
    selections: tuple[tuple[str, str], ...], code: str,
) -> None:
    with pytest.raises(ReleaseSelectionError) as caught:
        select_catalog_release(load_seed_catalog(REPO / "scenarios"), selections)
    assert caught.value.code == code


def test_selection_cannot_bypass_validation_of_unselected_history(tmp_path: Path) -> None:
    shutil.copytree(REPO / "scenarios", tmp_path / "scenarios")
    (tmp_path / "scenarios/fire/fire-smoke-room-01/r1.json").write_text("{", "utf-8")
    with pytest.raises(SeedCatalogError):
        select_catalog_release(load_seed_catalog(tmp_path / "scenarios"), (
            ("fire-smoke-room-01", "r2"),
        ))


def test_release_selection_requires_a_trusted_snapshot() -> None:
    history = load_seed_catalog(REPO / "scenarios")
    with pytest.raises(TypeError):
        select_catalog_release(history.seeds, (("fire-smoke-room-01", "r2"),))
    with pytest.raises(TypeError):
        ValidatedCatalog(history.seeds)


def test_legacy_gold_uses_explicit_r1_release_without_needing_r2_gold() -> None:
    package = load_development_gold_package(
        REPO / "evaluation/dev_gold", release("r1"), gold_version="dev-gold-r1",
    )
    assert len(package.cases) == 12
    assert all(case.schema_version == "1.0.0" and case.scenario_version == "r1"
               and case.review_status == "draft" for case in package.cases.values())


@pytest.mark.parametrize("family,scenario_id,original_id,original_ms,copy_ms", BASES)
async def test_both_distinct_copy_ids_reach_canonical_ingestion(
    family: str, scenario_id: str, original_id: str, original_ms: int, copy_ms: int,
) -> None:
    loaded = select_scenario_run(release("r2"), scenario_id, "r2", "duplicate")
    submissions = build_submissions(loaded, ReplayConfig(
        datetime(2026, 10, 24, tzinfo=UTC), "unpaced",
    ), f"copy-test-{scenario_id}")
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)
    assert [(await service.submit(submission)).status for submission in submissions] == [
        "accepted",
    ] * 5
    records = {item.record.evidence_id: item.record for item in store.accepted}
    original, duplicate = records[original_id], records[f"{original_id}-copy-01"]
    assert original.observed_at == duplicate.observed_at
    assert original.received_at != duplicate.received_at
    assert len(records) == 5


def test_cli_requires_release_for_multiversion_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(REPO / "scenarios")]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "RELEASE_SELECTION_REQUIRED"
    assert main([str(REPO / "scenarios"), "--select", "fire-smoke-room-01=r2",
                 "--select", "equipment-ahu-fan-fault-01=r2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["seeds"]) == 2 and report["uncovered_cells"] == []
    assert sum(len(cell["instances"]) for cell in report["coverage"]) == 12
