"""Check that the scenario runner accepts evidence from saved readings."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from incident_platform.buildings.simulation.scenario_export import (
    INVALID_READINGS,
    READINGS_CHANGED,
    REPORT_READING_MISSING,
    ScenarioExportError,
    ScenarioExportPolicy,
    export_scenario,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.evidence.model import EvidenceWithSource
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    load_scenario_json,
)
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import (
    REPLAY_COMPLETED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    ReplayConfig,
    replay,
)
from pydantic import ValidationError

_CASE = "room_sensor_readings"
_INPUT = "temperature_and_airflow"
_TEMP_POINT = "room_temperature_y"
_FLOW_POINT = "supply_airflow_y"
_TEMP_REPORT = "recorded_temperature"
_FLOW_REPORT = "recorded_airflow"
_ORIGIN = datetime(2026, 11, 25, 9, 0, tzinfo=UTC)


@pytest.fixture
def readings() -> bytes:
    values = (
        (0, 297.15, 0.5),
        (300, 296.57233406930936, 0.5),
        (600, 296.41227924186023, 0.25),
        (900, 296.51, 0.4),
    )
    return write_stable_json(
        {
            "building_id": "test_building",
            "design_revision": 1,
            "building_hash": "a" * 64,
            "fmu_checksum": "b" * 64,
            "signal_map_checksum": "c" * 64,
            "run_id": "room_simulation",
            "step_seconds": 300,
            "frames": [
                {
                    "time_seconds": second,
                    "readings": [
                        {
                            "entity_id": "room_air_temperature",
                            "point": _TEMP_POINT,
                            "quantity": "temperature",
                            "unit": "K",
                            "value": temperature,
                        },
                        {
                            "entity_id": "outlet_airflow",
                            "point": _FLOW_POINT,
                            "quantity": "airflow",
                            "unit": "kg/s",
                            "value": airflow,
                        },
                    ],
                }
                for second, temperature, airflow in values
            ],
        }
    )


def _reading(evidence_id: str, point: str, time_seconds: int) -> dict[str, object]:
    return {"evidence_id": evidence_id, "point": point, "time_seconds": time_seconds}


def _reports() -> list[dict[str, object]]:
    return [
        {
            **_reading(_FLOW_REPORT, _FLOW_POINT, 600),
            "event_id": "deliver_airflow",
            "received_offset_ms": 602000,
        },
        {
            **_reading(_TEMP_REPORT, _TEMP_POINT, 600),
            "event_id": "deliver_temperature",
            "received_offset_ms": 603000,
        },
    ]


def _policy(readings: bytes, **changes: object) -> ScenarioExportPolicy:
    return ScenarioExportPolicy.model_validate(
        {
            "readings_checksum": hash_bytes(readings),
            "scenario_id": _CASE,
            "scenario_input_id": _INPUT,
            "reports": _reports(),
            **changes,
        }
    )


async def test_clean_export_links_exact_readings_and_replays_current_evidence(
    readings: bytes,
) -> None:
    policy = _policy(readings)
    raw = export_scenario(readings, policy)
    assert raw == export_scenario(readings, policy)
    case = load_scenario_json(raw)
    assert [(event.sequence, event.received_offset_ms) for event in case.events] == [
        (1, 602000),
        (2, 603000),
    ]
    assert [event.evidence_input.observed_offset_ms for event in case.events] == [600000, 600000]
    assert [event.evidence_input.raw_ref for event in case.events] == [
        f"sha256:{hash_bytes(readings)}#/frames/2/readings/{index}" for index in (1, 0)
    ]
    assert [dict(event.evidence_input.payload) for event in case.events] == [
        {"signal": "airflow", "value": 0.25, "unit": "kg/s"},
        {"signal": "temperature", "value": 296.41227924186023, "unit": "K"},
    ]
    assert [event.evidence_input.entity_refs for event in case.events] == [
        ("outlet_airflow",),
        ("room_air_temperature",),
    ]
    assert b"fmu_checksum" not in raw and b"signal_map_checksum" not in raw

    selected = LoadedScenario(
        ScenarioRunContext(
            _CASE,
            _INPUT,
            case.scenario_instance_id,
            case.evidence_variant,
            f"equipment/{_CASE}/{_INPUT}.json",
        ),
        case.events,
    )
    store = InMemoryEvidenceStore()
    result = await replay(
        selected,
        EvidenceIngestionService(store),
        ReplayConfig(_ORIGIN, "unpaced"),
        run_id="sensor_replay",
    )
    assert result.status == REPLAY_COMPLETED
    assert [outcome.result.status for outcome in result.outcomes] == [SUBMISSION_ACCEPTED] * 2
    saved = store.accepted[0].record
    assert isinstance(saved, EvidenceWithSource)
    assert saved.schema_id.value == "evidence_with_source"
    assert saved.observed_at == "2026-11-25T09:10:00.000000Z"
    assert saved.received_at == "2026-11-25T09:10:02.000000Z"
    assert saved.raw_ref == case.events[0].evidence_input.raw_ref


def _variants() -> dict[str, object]:
    return {
        "clean": {},
        "missing": {"leave_out": [_TEMP_REPORT]},
        "delayed": {"delay": [{"evidence_id": _TEMP_REPORT, "delay_ms": 3000}]},
        "duplicate": {
            "inject": [
                {
                    "event_id": "deliver_copy",
                    "evidence_id": "airflow_report_copy",
                    "received_offset_ms": 605000,
                    "duplicates_evidence_id": _FLOW_REPORT,
                },
            ]
        },
        "conflicting": {
            "inject": [
                {
                    "event_id": "deliver_other_reading",
                    "evidence_id": "later_airflow",
                    "received_offset_ms": 905000,
                    "conflicts_with": [_FLOW_REPORT],
                },
            ]
        },
        "stale_irrelevant": {
            "inject": [
                {
                    "event_id": "deliver_older_reading",
                    "evidence_id": "earlier_airflow",
                    "received_offset_ms": 606000,
                    "flag": "stale",
                },
            ]
        },
    }


@pytest.mark.parametrize("copy_report", [True, False])
async def test_catalog_export_uses_the_current_evidence_rules(
    tmp_path: Path, readings: bytes, copy_report: bool
) -> None:
    variants = _variants()
    reserve = [
        _reading("later_airflow", _FLOW_POINT, 900),
        _reading("earlier_airflow", _FLOW_POINT, 0),
    ]
    if copy_report:
        reserve.append(_reading("airflow_report_copy", _FLOW_POINT, 600))
    else:
        variants["duplicate"] = {"redeliver": [{"evidence_id": _FLOW_REPORT, "after_ms": 3000}]}
    raw = export_scenario(readings, _policy(readings, variants=variants, reserve_reports=reserve))
    scenario_path = tmp_path / "equipment" / _CASE / f"{_INPUT}.json"
    scenario_path.parent.mkdir(parents=True)
    scenario_path.write_bytes(raw)
    checked_catalog = load_seed_catalog(tmp_path)
    config = ReplayConfig(_ORIGIN, "unpaced")

    for variant, event_count in (
        (BASE_REPORTS, 2),
        ("missing", 1),
        ("delayed", 2),
        ("duplicate", 3),
        ("conflicting", 3),
        ("stale_irrelevant", 3),
    ):
        store = InMemoryEvidenceStore()
        result = await run_scenario(
            checked_catalog,
            RunRequest(_CASE, _INPUT, variant),
            EvidenceIngestionService(store),
            config,
            new_run_id=lambda: "scenario_replay",
        )
        assert result.execution_status == REPLAY_COMPLETED
        assert len(result.outcomes) == event_count
        if variant == "duplicate" and not copy_report:
            assert result.outcomes[-1].result.status == SUBMISSION_DUPLICATE
            assert len(store.accepted) == 2
        else:
            assert all(row.result.status == SUBMISSION_ACCEPTED for row in result.outcomes)
            assert len(store.accepted) == event_count
        if variant == "delayed":
            saved = next(
                row.record for row in store.accepted if row.record.evidence_id == _TEMP_REPORT
            )
            assert saved.observed_at == "2026-11-25T09:10:00.000000Z"
            assert saved.received_at == "2026-11-25T09:10:06.000000Z"


def test_changed_bytes_invalidate_the_report_selection(readings: bytes) -> None:
    with pytest.raises(ScenarioExportError) as caught:
        export_scenario(readings + b"\n", _policy(readings))
    assert caught.value.code == READINGS_CHANGED


@pytest.mark.parametrize(
    "selection",
    [
        {"point": "unlisted_point"},
        {"time_seconds": 601},
        {"time_seconds": 1200},
    ],
)
def test_missing_point_or_time_rejects_the_export(
    readings: bytes, selection: dict[str, object]
) -> None:
    reports = _reports()
    reports[0].update(selection)
    with pytest.raises(ScenarioExportError) as caught:
        export_scenario(readings, _policy(readings, reports=reports))
    assert caught.value.code == REPORT_READING_MISSING


def test_the_current_scenario_validator_rejects_delivery_before_observation(
    readings: bytes,
) -> None:
    reports = _reports()
    reports[0]["received_offset_ms"] = 599999
    with pytest.raises(ScenarioValidationError) as caught:
        export_scenario(readings, _policy(readings, reports=reports))
    assert caught.value.violations[0].code == "OBSERVED_AFTER_RECEIVED"


@pytest.mark.parametrize("field", ["fault_schedule", "reference_answers", "raw_controls"])
def test_readings_with_non_observation_fields_are_rejected(readings: bytes, field: str) -> None:
    document = json.loads(readings)
    document[field] = ["private data"]
    changed = write_stable_json(document)
    with pytest.raises(ScenarioExportError) as caught:
        export_scenario(changed, _policy(changed))
    assert caught.value.code == INVALID_READINGS
    assert "private data" not in str(caught.value)


def test_unknown_fields_inside_a_reading_are_rejected(readings: bytes) -> None:
    document = json.loads(readings)
    document["frames"][2]["readings"][0]["fan_health"] = 0.5
    changed = write_stable_json(document)
    with pytest.raises(ScenarioExportError) as caught:
        export_scenario(changed, _policy(changed))
    assert caught.value.code == INVALID_READINGS


def test_duplicate_keys_in_readings_are_rejected(readings: bytes) -> None:
    changed = b'{"step_seconds": 0,' + readings[1:]
    with pytest.raises(ScenarioExportError) as caught:
        export_scenario(changed, _policy(changed))
    assert caught.value.code == INVALID_READINGS


def test_clean_export_rejects_selecting_the_same_reading_twice(readings: bytes) -> None:
    reports = _reports()
    reports[1]["point"] = _FLOW_POINT
    with pytest.raises(ValidationError, match="set contains duplicate elements"):
        _policy(readings, reports=reports)
