"""Check building geometry, physical links and files sent to the compiler."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from incident_platform.buildings.__main__ import main
from incident_platform.buildings.design.modelica import generate_model
from incident_platform.buildings.design.spec import (
    BuildingSpec,
    building_spec_hash,
    load_building_spec,
)
from incident_platform.buildings.design.static_map import build_static_artifacts
from incident_platform.buildings.simulation.recording import RunSchedule, schedule_inputs
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.digital_twin.map_io import load_dt_map_json
from pydantic import ValidationError

DESIGN_FILE = Path(__file__).resolve().parents[2] / "simulation/one_room/building.json"
# Tests edit the unchecked JSON to exercise wrong field types as well as values.
type DesignInput = dict[str, Any]


def _design_data() -> DesignInput:
    design: DesignInput = json.loads(DESIGN_FILE.read_bytes())
    return design


def test_same_values_give_the_same_building_hash_and_model_files() -> None:
    spec = load_building_spec(DESIGN_FILE.read_bytes())
    reordered_keys = dict(reversed(tuple(_design_data().items())))
    second = load_building_spec(json.dumps(reordered_keys).encode())
    assert BuildingSpec.model_json_schema()["additionalProperties"] is False
    assert building_spec_hash(spec) == building_spec_hash(second)
    first_files = generate_model(spec)
    assert first_files == generate_model(second)

    manifest = json.loads(first_files["build_files.json"])
    assert manifest["building_hash"] == building_spec_hash(spec)
    assert manifest["files"] == {
        name: hash_bytes(raw) for name, raw in first_files.items() if name != "build_files.json"
    }
    signals = json.loads(first_files["signal_map.json"])
    source = first_files["BuildingModel.mo"].decode()
    assert {port["unit"] for port in signals["measurements"]} == {"K", "kg/s"}
    for port in signals["measurements"]:
        assert f'output Real {port["point"]}' in source
    for port in signals["inputs"]:
        assert f'input Real {port["point"]}' in source
        assert f'input Boolean {port["activation_point"]}' in source
        assert f'output Real {port["applied_point"]}' in source


def test_full_office_model_and_map_share_the_same_design() -> None:
    office = DESIGN_FILE.parents[1] / "office_building/building.json"
    spec = load_building_spec(office.read_bytes())
    files = generate_model(spec)
    maps = build_static_artifacts(spec, data_as_of="2026-01-01T00:00:00Z")
    simulation = json.loads(files["signal_map.json"])
    scene = json.loads(maps["building_scene.json"])
    graph = load_dt_map_json(maps["building_map.json"])
    rooms = {space.entity_id for space in spec.spaces if space.thermal is not None}
    assert len(spec.floors) == 3 and len(rooms) == 9
    assert simulation["building_hash"] == scene["building_hash"] == building_spec_hash(spec)
    assert rooms <= {entity.entity_id for entity in graph.entities}
    assert {point["entity_id"] for point in simulation["measurements"]} == {
        sensor.entity_id for sensor in spec.sensors
    }
    assert len(simulation["measurements"]) == 19
    assert len(simulation["inputs"]) == 25
    points = SignalMap.model_validate(simulation)
    mapped = {item["entity_id"] for item in scene["objects"]}
    assert {p.entity_id for p in (*points.measurements, *points.inputs)} <= mapped
    for name in ("normal_run", "fan_changes", "cooling_changes", "biased_sensor"):
        schedule = RunSchedule.model_validate_json((office.parent / (name + ".json")).read_bytes())
        assert all(change.entity_id in mapped for change in schedule.controls)
        changes = schedule_inputs(schedule, points)
        if schedule.controls:
            assert set(changes) == {change.time_seconds for change in schedule.controls}
    assert {
        sensor.entity_id for sensor in spec.sensors
        if sensor.kind == "temperature_sensor" and sensor.room_id == "ground_center_office"
    } == {"ground_center_office_temperature", "ground_center_office_north_temperature"}
    assert {item.entity_id for item in spec.objects if item.kind == "power_panel"}.isdisjoint(
        {point.entity_id for point in (*points.measurements, *points.inputs)}
    )
    model = files["BuildingModel.mo"].decode()
    assert model.count("der(room_temperature_") == len(rooms)
    for link in spec.room_heat_links:
        first, second = link.room_ids
        assert f"({f'room_temperature_{first}'} - {f'room_temperature_{second}'})" in model
        assert f"({f'room_temperature_{second}'} - {f'room_temperature_{first}'})" in model


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda document: document["spaces"][0].update(
                outline_xz_m=[[0, 0], [8, 6], [0, 6], [8, 0]]
            ),
            "valid area", id="crossed_sides",
        ),
        pytest.param(
            lambda document: document["spaces"][0].update(
                outline_xz_m=[[0, 0], [8, 0], [11, 9], [0, 6]]
            ),
            "inside its floor", id="room_outside_floor",
        ),
        pytest.param(
            lambda document: document["equipment"][0].update(position_xz_m=[20, 20]),
            "inside its space", id="equipment_outside_room",
        ),
        pytest.param(
            lambda document: document["sensors"][0].update(room_id="unknown_room"),
            "objects of the required kind", id="sensor_without_room",
        ),
        pytest.param(
            lambda document: document["equipment"][1].update(rated_airflow_kg_s=2),
            "available airflow", id="outlet_needs_too_much_air",
        ),
        pytest.param(
            lambda document: document["equipment"].pop(),
            "exactly one air outlet", id="room_without_air_outlet",
        ),
        pytest.param(
            lambda document: document["units"].update(temperature="degC"),
            "temperature", id="wrong_temperature_unit",
        ),
        pytest.param(
            lambda document: document["spaces"][0]["thermal"].update(heat_capacity_j_per_k=-4),
            "greater than 0", id="negative_heat_capacity",
        ),
        pytest.param(
            lambda document: document["equipment"][0]["fan"].update(
                entity_id=document["sensors"][0]["entity_id"]
            ),
            "duplicate", id="reused_equipment_id",
        ),
    ],
)
def test_rejects_bad_design_values(
    change: Callable[[DesignInput], object], message: str
) -> None:
    design = _design_data()
    change(design)
    with pytest.raises(ValidationError, match=message):
        load_building_spec(json.dumps(design).encode())


def test_rooms_can_share_a_wall_and_cannot_share_floor_area() -> None:
    design = _design_data()
    design["spaces"][0]["outline_xz_m"] = [[0, 0], [8, 0], [8, 5], [0, 5]]
    corridor = {
        "entity_id": "main_corridor", "kind": "corridor", "floor_id": "office_floor",
        "outline_xz_m": [[0, 5], [8, 5], [8, 6], [0, 6]],
    }
    design["spaces"].append(corridor)
    assert len(load_building_spec(json.dumps(design).encode()).spaces) == 2
    corridor["outline_xz_m"] = [[0, 4], [8, 4], [8, 6], [0, 6]]
    with pytest.raises(ValidationError, match="outlines.*overlap"):
        load_building_spec(json.dumps(design).encode())


def test_rejects_unsupported_equipment_before_generating_a_model() -> None:
    design = _design_data()
    design["equipment"][0]["kind"] = "boiler"
    with pytest.raises(ValueError, match="UNSUPPORTED_COMPONENT"):
        load_building_spec(json.dumps(design).encode())


def test_rejects_duplicate_keys_and_nonfinite_numbers() -> None:
    with pytest.raises(InvalidJsonError, match="DUPLICATE_JSON_KEY"):
        load_building_spec(b'{"building_id":"office","building_id":"workshop"}')
    with pytest.raises(InvalidJsonError, match="NON_FINITE_NUMBER"):
        load_building_spec(b'{"outdoor_temperature_k":NaN}')


def test_generation_uses_a_new_directory(tmp_path: Path) -> None:
    directory = tmp_path / "model"
    command = ["generate", str(DESIGN_FILE), str(directory)]
    assert main([*command, "--step-seconds", "120"]) == 0
    settings = json.loads((directory / "resources/config.json").read_bytes())
    assert settings["step"] == 120
    original = (directory / "BuildingModel.mo").read_bytes()
    with pytest.raises(SystemExit) as rejected:
        main([*command, "--step-seconds", "300"])
    assert rejected.value.code == 2
    assert (directory / "BuildingModel.mo").read_bytes() == original
