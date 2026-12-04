"""Check evidence copies, repeated delivery and case selection."""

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

from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.scenario.case_sets import (
    AIR_HANDLER_FAN_FAULT,
    REPORTS_WITH_COPIES,
    SMOKE_IN_ROOM,
)
from incident_platform.scenario.catalog import (
    ScenarioInputSelectionError,
    SeedCatalogError,
    ValidatedCatalog,
    coverage_matrix,
    load_seed_catalog,
    select_scenario_inputs,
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
    ExpectedEvidenceCopies,
    ScenarioWithCopyRule,
    ScenarioWithRepeatRule,
    generate_variant,
)

REPO = Path(__file__).resolve().parents[4]
BASES = (
    (SMOKE_IN_ROOM, "ev-sd-201-alarm", "copy_of_room_smoke_alarm", 2000, 3000),
    (AIR_HANDLER_FAN_FAULT, "ev-ahu-3-fan-fault", "copy_of_fan_fault_report", 1000, 61000),
)
COPY_CASES = [
    pytest.param(*case, id=name)
    for case, name in zip(BASES, ("smoke-in-room", "air-handler-fan-fault"), strict=True)
]
# Mutations intentionally replace arbitrary wire fields to test validation failures.
Document = dict[str, Any]


def copy_case_data() -> Document:
    return json.loads((REPO / "scenarios/fire/smoke_in_room/reports_with_copies.json").read_text("utf-8"))


def release(revision: str) -> ValidatedCatalog:
    return select_scenario_inputs(load_seed_catalog(REPO / "scenarios"), tuple(
        (scenario_id, revision) for scenario_id, *_ in BASES
    ))


@pytest.mark.parametrize("source_name,model", [
    pytest.param("smoke_in_room/sensor_and_staff_reports.json", ScenarioWithRepeatRule, id="repeated-delivery"),
    pytest.param("smoke_in_room/reports_with_copies.json", ScenarioWithCopyRule, id="new-report-copy"),
])
def test_source_uses_the_right_evidence_copy_rule(
    source_name: str, model: type[ScenarioWithRepeatRule | ScenarioWithCopyRule],
) -> None:
    path = REPO / "scenarios/fire" / source_name
    parsed = load_scenario_base_json(path.read_bytes())
    assert type(parsed) is model
    document = json.loads(path.read_text("utf-8"))
    other = ScenarioWithCopyRule if model is ScenarioWithRepeatRule else ScenarioWithRepeatRule
    with pytest.raises(ValidationError):
        other.model_validate(document)


def test_case_with_copies_rejects_the_old_format_field() -> None:
    document = copy_case_data()
    document["schema_version"] = "unexpected_format"
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert any(v.code == "extra_forbidden" and v.loc == ("schema_version",) for v in caught.value.violations)


@pytest.mark.parametrize("scenario_id,original_id,copy_id,original_ms,copy_ms", COPY_CASES)
def test_evidence_copy_appears_only_in_duplicate_case(
    scenario_id: str, original_id: str, copy_id: str, original_ms: int, copy_ms: int,
) -> None:
    catalog = load_seed_catalog(REPO / "scenarios")
    earlier_case = catalog.find(scenario_id, "sensor_and_staff_reports")
    later_case = catalog.find(scenario_id, REPORTS_WITH_COPIES)
    assert earlier_case is not None and later_case is not None
    generated = generate_variant(later_case.base, "duplicate")
    events = {e.evidence_input.evidence_id: e for e in generated.instance.events}
    assert len(events) == len(generated.instance.events) == len(later_case.base.events) + 1 == 5
    assert events[original_id].received_offset_ms == original_ms
    assert events[copy_id].received_offset_ms == copy_ms
    assert events[original_id].evidence_input.identity_content(include_evidence_id=False) == (
        events[copy_id].evidence_input.identity_content(include_evidence_id=False)
    )
    assert isinstance(generated.expected_changes, ExpectedEvidenceCopies)
    assert generated.expected_changes.duplicate_pairs == ((copy_id, original_id),)
    assert generated.expected_changes.redelivery_events == ()
    assert parse_scenario_base(later_case.base.model_dump(mode="json", exclude_unset=True)) == later_case.base
    wire = dump_scenario(generated.instance)
    assert "schema_version" not in wire
    assert "duplicates_evidence_id" not in json.dumps(wire)
    assert "duplicate_pairs" not in json.dumps(wire)
    for condition in EVIDENCE_VARIANTS:
        if condition == "duplicate":
            continue
        old = dump_scenario(generate_variant(earlier_case.base, condition).instance)
        new = dump_scenario(generate_variant(later_case.base, condition).instance)
        old["scenario_input_id"] = REPORTS_WITH_COPIES
        assert new == old
        assert copy_id not in {e.evidence_input.evidence_id
                               for e in generate_variant(later_case.base, condition).instance.events}


@pytest.mark.parametrize("field,value", [
    ("source_id", "other-source"), ("modality", "field_report"),
    ("observed_offset_ms", 1), ("entity_refs", ["other-entity"]),
    ("payload", {"different": True}), ("raw_ref", "raw:different"),
    ("processing_steps", [{"operation": "different", "producer": "different"}]),
    ("quality", {}),
])
def test_every_nonidentity_copy_field_stays_the_same(field: str, value: object) -> None:
    document = copy_case_data()
    document["reserve_evidence"][-1][field] = value
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert "NON_IDENTICAL_DUPLICATE" in {v.code for v in caught.value.violations}


def test_copy_comparison_keeps_ordered_values() -> None:
    document = copy_case_data()
    original = document["events"][0]["evidence_input"]
    duplicate = document["reserve_evidence"][-1]
    original["entity_refs"] = ["room-201", "sensor-201"]
    duplicate["entity_refs"] = ["sensor-201", "room-201"]
    original["payload"] = {"reading": 1, "zero": 0, "ordered": [True, 2]}
    duplicate["payload"] = {"ordered": [True, 2.0], "zero": -0.0, "reading": 1.0}
    original["processing_steps"] = [
        {"operation": "read_temperature", "producer": "sensor"},
        {"operation": "normalize", "producer": "adapter"},
    ]
    duplicate["processing_steps"] = copy.deepcopy(original["processing_steps"])
    parse_scenario_base(document)
    bad_bool = copy.deepcopy(document)
    bad_bool["reserve_evidence"][-1]["payload"]["reading"] = True
    bad_order = copy.deepcopy(document)
    bad_order["reserve_evidence"][-1]["processing_steps"].reverse()
    bad_payload_order = copy.deepcopy(document)
    bad_payload_order["reserve_evidence"][-1]["payload"]["ordered"].reverse()
    for invalid in (bad_bool, bad_order, bad_payload_order):
        with pytest.raises(ScenarioValidationError, match="NON_IDENTICAL_DUPLICATE"):
            parse_scenario_base(invalid)


def test_quality_absence_is_not_equal_to_present_empty_quality() -> None:
    document = copy_case_data()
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
        event_id=d["events"][0]["event_id"]), "DUPLICATE_EVENT_ID"),
    (received_before_observation, "OBSERVED_AFTER_RECEIVED"),
    (lambda d: d["variants"]["duplicate"].update(redeliver=[]), "INVALID_COPY_RULE"),
])
def test_invalid_copy_rules_report_exact_field_errors(
    mutate: Callable[[Document], None], code: str,
) -> None:
    document = copy_case_data()
    mutate(document)
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert code in {v.code for v in caught.value.violations}


@pytest.mark.parametrize("condition", ["conflicting", "stale_irrelevant"])
def test_evidence_copy_cannot_be_shared_between_conditions(condition: str) -> None:
    document = copy_case_data()
    copy_id = document["variants"]["duplicate"]["inject"][0]["evidence_id"]
    document["variants"][condition]["inject"][0]["evidence_id"] = copy_id
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(document)
    assert "DUPLICATE_COPY_REUSED" in {v.code for v in caught.value.violations}


def test_active_release_counts_two_bases_and_twelve_instances() -> None:
    history = load_seed_catalog(REPO / "scenarios")
    # The older case set still contains two cases after six more cases were added.
    assert len(history) == 10
    with pytest.raises(ScenarioInputSelectionError, match="SCENARIO_INPUT_SELECTION_REQUIRED"):
        coverage_matrix(history)
    selected = select_scenario_inputs(history, tuple(
        (scenario_id, REPORTS_WITH_COPIES) for scenario_id, *_ in BASES
    ))
    assert len(selected) == 2 and all(s.base.scenario_input_id == REPORTS_WITH_COPIES for s in selected)
    assert selected.input_ids(SMOKE_IN_ROOM) == [REPORTS_WITH_COPIES]
    assert selected.find(SMOKE_IN_ROOM, "sensor_and_staff_reports") is None
    assert sum(len(ids) for ids in coverage_matrix(selected).values()) == 12
    assert all(len(ids) == 1 for ids in coverage_matrix(selected).values())
    for seed in selected:
        assert seed is history.find(seed.base.scenario_id, seed.base.scenario_input_id)
    assert copy.copy(selected) is selected and copy.deepcopy(selected) is selected
    with pytest.raises(AttributeError):
        selected._seeds = ()
    with pytest.raises(TypeError):
        pickle.dumps(selected)


@pytest.mark.parametrize("selections,code", [
    ((), "SCENARIO_INPUT_SELECTION_REQUIRED"),
    (((SMOKE_IN_ROOM, "latest"),), "SCENARIO_INPUT_NOT_FOUND"),
    ((("unknown", REPORTS_WITH_COPIES),), "SCENARIO_INPUT_NOT_FOUND"),
    (((SMOKE_IN_ROOM, "sensor_and_staff_reports"), (SMOKE_IN_ROOM, REPORTS_WITH_COPIES)),
     "SCENARIO_SELECTED_TWICE"),
    (((SMOKE_IN_ROOM, REPORTS_WITH_COPIES), (SMOKE_IN_ROOM, REPORTS_WITH_COPIES)),
     "SCENARIO_SELECTED_TWICE"),
])
def test_release_selection_never_chooses_implicitly(
    selections: tuple[tuple[str, str], ...], code: str,
) -> None:
    with pytest.raises(ScenarioInputSelectionError) as caught:
        select_scenario_inputs(load_seed_catalog(REPO / "scenarios"), selections)
    assert caught.value.code == code


def test_selection_cannot_bypass_validation_of_unselected_history(tmp_path: Path) -> None:
    shutil.copytree(REPO / "scenarios", tmp_path / "scenarios")
    (tmp_path / "scenarios/fire/smoke_in_room/sensor_and_staff_reports.json").write_text("{", "utf-8")
    with pytest.raises(SeedCatalogError):
        select_scenario_inputs(load_seed_catalog(tmp_path / "scenarios"), (
            (SMOKE_IN_ROOM, REPORTS_WITH_COPIES),
        ))


def test_release_selection_rejects_unchecked_catalog() -> None:
    history = load_seed_catalog(REPO / "scenarios")
    with pytest.raises(TypeError):
        select_scenario_inputs(history.seeds, ((SMOKE_IN_ROOM, REPORTS_WITH_COPIES),))
    with pytest.raises(TypeError):
        ValidatedCatalog(history.seeds)


@pytest.mark.parametrize("scenario_id,original_id,copy_id,original_ms,copy_ms", COPY_CASES)
async def test_distinct_copy_ids_are_saved_as_separate_evidence(
    scenario_id: str, original_id: str, copy_id: str, original_ms: int, copy_ms: int,
) -> None:
    loaded = select_scenario_run(release(REPORTS_WITH_COPIES), scenario_id, REPORTS_WITH_COPIES, "duplicate")
    submissions = build_submissions(loaded, ReplayConfig(
        datetime(2026, 10, 24, tzinfo=UTC), "unpaced",
    ), f"copy-test-{scenario_id}")
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)
    assert [(await service.submit(submission)).status for submission in submissions] == [
        "accepted",
    ] * 5
    records = {item.record.evidence_id: item.record for item in store.accepted}
    original, duplicate = records[original_id], records[copy_id]
    assert original.observed_at == duplicate.observed_at
    assert original.received_at != duplicate.received_at
    assert len(records) == 5


def test_cli_requires_release_for_multiversion_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(REPO / "scenarios")]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "SCENARIO_INPUT_SELECTION_REQUIRED"
    assert main([str(REPO / "scenarios"), "--select", "smoke_in_room=reports_with_copies",
                 "--select", "air_handler_fan_fault=reports_with_copies"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["seeds"]) == 2 and report["uncovered_cells"] == []
    assert sum(len(cell["instances"]) for cell in report["coverage"]) == 12
