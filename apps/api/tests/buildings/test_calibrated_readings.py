import json
from dataclasses import asdict
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from incident_platform.buildings.analysis.calibrated_readings import (
    CalibratedReadingPlans,
    SourceReadingUnavailable,
)
from incident_platform.buildings.analysis.measurement_search import SearchSettings
from incident_platform.buildings.analysis.source_readings import assess_source_readings
from incident_platform.buildings.design.scene import BuildingSource
from incident_platform.buildings.reports.incident_context import (
    ReportBuildingContext,
    SourceState,
    TimedReading,
)
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    PointReading,
    ReadingKind,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.digital_twin.query_model import MapIdentity

WHEN = "2026-01-01T00:10:00Z"
MODEL = hash_bytes(b"independent-model")
MAP = hash_bytes(b"signal-map")


def installed(*, indistinguishable=False, single_class=False, reference_unit=None,
              times=(0, 300, 600), early_only=False):
    document = {
        "schema_id": "building_temporal_reading_calibration",
        "building_id": "building_a", "model_checksum": MODEL, "signal_map_checksum": MAP,
        "uncertainty_policy": "Independent sample path dispersion.",
        "policy_source_checksum": hash_bytes(b"policy"),
        "settings": asdict(SearchSettings(4, 600, 0.25, 0.015, 0.00006)),
        "extra_read_limit": 2, "times": list(times), "baseline_source": "candidate_a",
        "points": [{"point": "temperature", "entity_id": "thermometer", "quantity": "temperature",
                    "unit": "K", "error_scale": 0.5}],
        "rows": [
            {"source_class": "candidate_a", "run_id": "calibration_a",
             "recording_checksum": hash_bytes(b"a"), "values": [300.0, 301.0, 302.0],
             "rooms_by_step": [[], [], []]},
            {"source_class": "candidate_a" if single_class else "candidate_b", "run_id": "calibration_b",
             "recording_checksum": hash_bytes(b"b"),
             "values": [300.0, 301.0, 302.0] if indistinguishable else ([310.0, 301.0, 302.0] if early_only else [310.0, 311.0, 312.0]),
             "rooms_by_step": [["room"], ["room"], ["room"]]},
        ],
    }
    if reference_unit is not None:
        document["points"].append({
            "point": "reference", "entity_id": "reference_thermometer",
            "quantity": "temperature", "unit": reference_unit, "error_scale": 0.5,
        })
        for row in document["rows"]:
            row["values"] = [value for item in row["values"] for value in (item, item)]
    for row in document["rows"]:
        row["reference_values"] = list(document["rows"][0]["values"])
        row["reference_run_id"] = "separate_" + row["run_id"]
        row["reference_recording_checksum"] = hash_bytes(row["reference_run_id"].encode())
    raw = json.dumps(document).encode()
    plans = CalibratedReadingPlans(SimpleNamespace(buildings={
        "building_a": SimpleNamespace(reading_models=(raw,), reading_references=())
    }))
    checked = Mock()
    checked.definition.reference_run.run_id = "independent_reference"
    checked.definition.files.reference_observations.checksum = hash_bytes(b"reference_readings")
    normal = dict(zip(times, (300.0, 301.0, 302.0), strict=True))
    checked.read.side_effect = lambda value: tuple(
        item.model_copy(update={"reading": item.reading.model_copy(update={"value": normal[item.simulation_second]})})
        for item in value.history
    )
    plans.references["building_a", "scored_run"] = checked
    return plans


def context():
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    run = BuildingRun(
        run_id="scored_run", source_id="recorded_building",
        source=BuildingSource(
            building_id="building_a", design_revision=1, building_hash=MODEL,
            map_ref=MapIdentity(map_id="building_a", map_revision="checked_map", value=MAP,
                               hash_algorithm=SHA256_ALGORITHM, json_format=JSON_FORMAT_RFC8785,
                               hash_fields="building_map"),
        ), model_checksum=MODEL, signal_map_checksum=MAP, origin=origin.isoformat(),
        step_seconds=300, collect_every_seconds=1,
    )
    readings = tuple(TimedReading(
        simulation_second=second, simulated_observed_at=run.observed_at(second).isoformat(), received_at=WHEN,
        reading=PointReading(point="temperature", entity_id="thermometer",
                             kind=ReadingKind.TEMPERATURE, unit="K", value=value),
    ) for second, value in [(0, 300.0), (300, 301.0), (600, 999.0)])
    return ReportBuildingContext(
        run=run, report_received_at=WHEN, intake_received_at=WHEN, read_at=WHEN,
        through_simulation_second=300, source_state=SourceState.CURRENT, source_end=None,
        paths=({"point":"temperature", "entity_id":"thermometer", "room_id":"room",
                "equipment_ids":(), "relation_ids":("reads_room",)},),
        equipment_outside_rooms=(), history=readings, latest=(readings[1],),
    )


def report():
    return SimpleNamespace(record=SimpleNamespace(evidence_id="report", entity_refs=("thermometer",)))


@pytest.mark.asyncio
async def test_exact_building_model_map_and_calibration_run_are_required():
    plans = installed()
    for field, target in [("model_checksum", hash_bytes(b"other")), ("signal_map_checksum", hash_bytes(b"other")),
                          ("run_id", "building_calibration_a")]:
        value = context()
        value = value.model_copy(update={"run": value.run.model_copy(update={field: target})})
        with pytest.raises(SourceReadingUnavailable):
            await plans.plan(report(), value)
    value = context()
    value = value.model_copy(update={"run": value.run.model_copy(update={"source": value.run.source.model_copy(update={"building_id": "building_b"})})})
    with pytest.raises(SourceReadingUnavailable, match="model_map_not_supported"):
        await plans.plan(report(), value)


@pytest.mark.asyncio
async def test_saved_time_and_arrival_cutoffs_keep_temporal_budget():
    value = context()
    plan = await installed().plan(report(), value)
    assert [choice.second for choice in plan.search.choices] == [0]
    assert [choice.observed_second for choice in plan.search.choices] == [0]
    assert plan.search.settings.read_limit == 4 and plan.extra_read_limit == 2
    assert 999.0 not in plan.returned_values.values()
    result = assess_source_readings(plan, "report", value)
    assert result is not None and result.source == "candidate_a"
    assert all(reading.simulation_second <= 300 for reading in result.selected_readings)
    value = value.model_copy(update={"history": tuple(item.model_copy(update={"received_at": "2026-01-01T00:11:00Z"}) for item in value.history)})
    with pytest.raises(SourceReadingUnavailable, match="matched_reference_readings_incomplete"):
        await installed().plan(report(), value)


@pytest.mark.asyncio
async def test_indistinguishable_or_missing_readings_do_not_become_normal():
    value = context()
    plan = await installed(indistinguishable=True).plan(report(), value)
    result = assess_source_readings(plan, "report", value)
    assert result is not None and result.source is None
    value = value.model_copy(update={"history": ()})
    with pytest.raises(SourceReadingUnavailable, match="matched_reference_readings_incomplete"):
        await installed().plan(report(), value)
    with pytest.raises(ValueError, match="multiple candidate sources"):
        installed(single_class=True)


def test_default_loader_installs_the_catalog_plan_without_a_reading_env_switch(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from incident_platform.buildings.analysis import environment_setup

    monkeypatch.setenv("BUILDING_ANALYSIS_MODEL", "installed-test-model")
    monkeypatch.setenv("BUILDING_ANALYSIS_SOURCE_PROFILE", "checked-catalog.json")
    monkeypatch.delenv("BUILDING_ANALYSIS_READING_PROFILE", raising=False)
    sources = SimpleNamespace(buildings={})
    monkeypatch.setattr(environment_setup, "load_analysis_sources", lambda _: sources)
    monkeypatch.setattr(environment_setup, "BuildingAnalysisSetup", lambda *args, **kwargs: SimpleNamespace(
        check_sources=AsyncMock(), make_runner=Mock(), engine=Mock(), read_source_history=AsyncMock(),
    ))
    installation = environment_setup.build_analysis_installation(database_url="unused-in-unit-test")
    assert installation.plan_source_readings is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("other_room,other_unit,paired", [
    ("room", "K", True), ("other_room", "K", False),
])
async def test_same_room_temperature_pair_is_checked_before_single_point_stop(
    other_room, other_unit, paired,
):
    value = context()
    value = value.model_copy(update={"paths": value.paths + (value.paths[0].model_copy(update={
        "point":"reference", "entity_id":"reference_thermometer", "room_id":other_room,
    }),)})
    value = value.model_copy(update={"history": value.history + tuple(TimedReading(
        simulation_second=second, simulated_observed_at=value.run.observed_at(second).isoformat(), received_at=WHEN,
        reading=PointReading(point="reference", entity_id="reference_thermometer",
                             kind=ReadingKind.TEMPERATURE, unit=other_unit, value=reading),
    ) for second, reading in [(0, 310.0), (300, 311.0), (600, 999.0)])})
    plan = await installed(reference_unit=other_unit).plan(report(), value)
    result = assess_source_readings(plan, "report", value)
    assert result is not None
    if paired:
        assert result.reads == 2
        assert result.source is None and result.outside_model
        assert {reading.reading.entity_id for reading in result.selected_readings} == {
            "thermometer", "reference_thermometer",
        }
        assert {reading.simulation_second for reading in result.selected_readings} == {0}
    else:
        assert not plan.comparison_reads
        assert result.reads == 1 and result.source is None
    assert all(reading.simulation_second <= 300 for reading in result.selected_readings)


@pytest.mark.asyncio
async def test_temperature_comparison_rejects_model_unit_mismatch():
    value = context()
    value = value.model_copy(update={"paths": value.paths + (value.paths[0].model_copy(update={
        "point":"reference", "entity_id":"reference_thermometer", "room_id":"room",
    }),)})
    value = value.model_copy(update={"history": value.history + (TimedReading(
        simulation_second=0, simulated_observed_at=value.run.observed_at(0).isoformat(), received_at=WHEN,
        reading=PointReading(point="reference", entity_id="reference_thermometer",
                             kind=ReadingKind.TEMPERATURE, unit="K", value=300),
    ),)})
    with pytest.raises(SourceReadingUnavailable, match="physical_reading_contract_mismatch"):
        await installed(reference_unit="C").plan(report(), value)


@pytest.mark.asyncio
async def test_saved_observation_age_is_not_new_measurement_wait():
    value = context()
    value = value.model_copy(update={"through_simulation_second": 1800})
    value = value.model_copy(update={"history": tuple(TimedReading(
        simulation_second=second, simulated_observed_at=value.run.observed_at(second).isoformat(), received_at=WHEN,
        reading=PointReading(point="temperature", entity_id="thermometer",
                             kind=ReadingKind.TEMPERATURE, unit="K", value=number),
    ) for second, number in [(0, 300.0), (900, 301.0), (1800, 302.0)])})
    plan = await installed(times=(0, 900, 1800), early_only=True).plan(report(), value)
    assert plan.search.settings.last_second == 0
    assert plan.search.settings.read_limit == 4 and plan.extra_read_limit == 2
    assert {choice.observed_second for choice in plan.search.choices} == {0}
    assert {item.simulation_second for item in plan.saved_history} == {0, 900, 1800}
    result = assess_source_readings(plan, "report", value)
    assert result is not None and result.source == "candidate_a"
    assert result.reads == 1
    assert result.selected_readings[0].simulation_second == 0


@pytest.mark.asyncio
async def test_selected_evidence_excludes_points_received_after_report_read():
    value = context()
    late = value.history[0].model_copy(update={
        "received_at": "2026-01-01T00:11:00Z",
        "reading": value.history[0].reading.model_copy(update={"entity_id": "unrelated_thermometer"}),
    })
    value = value.model_copy(update={"history": value.history + (late,)})
    plan = await installed().plan(report(), value)
    result = assess_source_readings(plan, "report", value)
    assert result is not None and result.source == "candidate_a"
    assert result.selected_readings == (value.history[0],)

@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing", "shifted"])
async def test_reference_requires_exact_sample_times(change):
    plans = installed()
    checked = plans.references["building_a", "scored_run"]
    original = checked.read.side_effect
    def altered(value):
        samples = original(value)
        if change == "missing":
            return tuple(item for item in samples if item.simulation_second != 0)
        return tuple(item.model_copy(update={
            "simulation_second": item.simulation_second + 300,
        }) for item in samples)
    checked.read.side_effect = altered
    with pytest.raises(SourceReadingUnavailable, match="matched_reference_readings_incomplete"):
        await plans.plan(report(), context())


@pytest.mark.asyncio
async def test_known_anomaly_cannot_be_normal_even_when_selected_read_was_consistent():
    value = context()
    value = value.model_copy(update={"history": tuple(
        item.model_copy(update={"reading": item.reading.model_copy(update={"value": 301.1})})
        if item.simulation_second == 300 else item for item in value.history
    )})
    plan = await installed().plan(report(), value)
    result = assess_source_readings(plan, "report", value)
    assert result is not None and result.source is None
    assert result.reference_matches_history is False
    assert result.saved_readings_checked == 2
    assert result.assessment_readings[0].simulation_second == 300


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["value", "arrival", "time"])
async def test_database_history_must_match_report_values_and_cutoff(change):
    from unittest.mock import AsyncMock
    plans = installed()
    value = context()
    history = list(value.history[:2])
    if change == "value":
        history[0] = history[0].model_copy(update={
            "reading": history[0].reading.model_copy(update={"value": 305.0}),
        })
    elif change == "arrival":
        history[0] = history[0].model_copy(update={"received_at": "2026-01-01T00:11:00Z"})
    else:
        history[0] = history[0].model_copy(update={"simulated_observed_at": "2026-01-01T00:05:00Z"})
    plans._load_history = AsyncMock(return_value=tuple(history))
    with pytest.raises(ValueError, match="Source history must match"):
        await plans.plan(report(), value)


@pytest.mark.asyncio
async def test_shorter_run_step_keeps_observations_between_calibration_times():
    from unittest.mock import AsyncMock

    value = context()
    value = value.model_copy(update={"run": value.run.model_copy(update={"step_seconds": 100})})
    saved = tuple(value.history[0].model_copy(update={
        "simulation_second": second,
        "simulated_observed_at": value.run.observed_at(second).isoformat(),
        "reading": value.history[0].reading.model_copy(update={"value": number}),
    }) for second, number in ((0, 300.0), (100, 310.0), (200, 300.0), (300, 301.0)))
    plans = installed()
    loader = AsyncMock(return_value=saved)
    plans._load_history = loader
    plans.references["building_a", "scored_run"].read.side_effect = lambda checked: tuple(
        item.model_copy(update={"reading": item.reading.model_copy(update={
            "value": 301.0 if item.simulation_second == 300 else 300.0,
        })}) for item in checked.history
    )
    plan = await plans.plan(report(), value)
    loader.assert_awaited_once_with(value, (0, 100, 200, 300))
    assert {item.simulation_second for item in plan.saved_history} == {0, 100, 200, 300}
    assert any(choice.observed_second == 100 for choice in plan.search.choices)
    assert not plan.reference_matches_history
