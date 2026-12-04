import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from incident_platform.buildings.analysis.analysis_sources import SourceFile
from incident_platform.buildings.analysis.request_context import _scope_messages
from incident_platform.buildings.analysis.saved_operating_reference import (
    SavedReferenceFiles,
    saved_operating_reference_records,
)
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.buildings.simulation.observations import ObservationBatch
from incident_platform.common.content_hash import hash_bytes
from incident_platform.inference.model import Message


def paired_files(tmp_path):
    def save(name, value):
        raw = json.dumps(value).encode()
        (tmp_path / name).write_bytes(raw)
        return SourceFile(path=name, checksum=hash_bytes(raw))
    design = json.loads((Path(__file__).resolve().parents[4] / "simulation/one_room/building.json").read_text())
    design["building_id"] = "office"
    design_file = save("design.json", design)
    building_hash = building_spec_hash(load_building_spec((tmp_path / "design.json").read_bytes()))
    model_hash = hash_bytes(b"model")
    assert design_file.checksum != building_hash
    signals = {
        "building_id": "office", "design_revision": design["design_revision"], "building_hash": building_hash,
        "measurements": [
            {"entity_id": sensor, "point": point, "quantity": "temperature", "unit": "K"}
            for sensor, point in [("room_sensor", "room_y"), ("other_sensor", "other_y")]
        ],
        "inputs": [
            {"entity_id": entity, "quantity": quantity, "point": point,
             "activation_point": point + "_activate", "applied_point": point + "_applied",
             "min": lower, "max": upper, "normal": normal, "unit": unit}
            for entity, quantity, point, lower, upper, normal, unit in [
                ("office", "outdoor_temperature", "weather_u", 250, 330, 298, "K"),
                ("fan", "fan_health", "fan_u", 0.2, 1, 1, "1"),
            ]
        ],
    }
    signal_file = save("signals.json", signals)
    source = SimpleNamespace(building_id="office", design_revision=design["design_revision"], building_hash=building_hash)
    def run(name):
        return SimpleNamespace(run_id=name, source=source, model_checksum=model_hash,
                               signal_map_checksum=signal_file.checksum, step_seconds=300)
    reference_run, current = run("reference_run"), run("current_run")
    base_controls = [
        {"entity_id": "office", "quantity": "outdoor_temperature", "time_seconds": t, "value": v}
        for t, v in [(0, 303), (300, 305)]
    ]
    baseline = {"step_seconds": 300, "duration_seconds": 900, "controls": base_controls}
    incident = {**baseline, "controls": base_controls + [
        {"entity_id": "fan", "quantity": "fan_health", "time_seconds": 300, "value": 0.5},
    ]}
    reference_schedule, current_schedule = save("baseline.json", baseline), save("incident.json", incident)
    def settings(run, schedule):
        return {"run_id": run.run_id, "building_id": "office", "design_checksum": design_file.checksum,
                "model_checksum": model_hash, "signal_map_checksum": signal_file.checksum,
                "schedule_checksum": schedule.checksum, "step_seconds": 300, "duration_seconds": 900}
    batches = tuple(ObservationBatch.model_validate({
        "simulation_second": time, "received_at": f"2026-01-01T00:0{index}:00Z",
        "readings": [
            {"entity_id": "room_sensor", "point": "room_y", "kind": "temperature", "unit": "K", "value": 298 + index},
            {"entity_id": "other_sensor", "point": "other_y", "kind": "temperature", "unit": "K", "value": 310},
            {"entity_id": "fan", "point": "fan_u", "kind": "fan_setting", "unit": "1", "value": 1},
        ],
    }) for index, time in enumerate((0, 300, 600), start=1))
    files = SavedReferenceFiles(
        design=design_file,
        reference_observations=save("reference_observations.json", {
            "run_id": reference_run.run_id,
            "observations": [batch.model_dump(mode="json") for batch in batches],
        }),
        reference_settings=save("reference_settings.json", settings(reference_run, reference_schedule)),
        current_settings=save("current_settings.json", settings(current, current_schedule)),
        reference_schedule=reference_schedule, current_schedule=current_schedule, signal_map=signal_file,
    )
    context = SimpleNamespace(
        run=current, read_at="2026-01-01T00:10:00.000000Z", through_simulation_second=300,
        paths=(SimpleNamespace(point="room_y", entity_id="room_sensor"),),
        history=tuple(SimpleNamespace(simulation_second=t) for t in (0, 300, 600)), latest=(),
    )
    return files, reference_run, batches, context, save


def test_saved_reference_accepts_variable_weather_without_controls_other_rooms_or_future(tmp_path):
    files, run, _batches, context, _ = paired_files(tmp_path)
    records = saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")
    assert len(records) == 1
    record = records[0].model_dump(mode="json")
    assert record["payload"]["readings"] == [
        {"simulation_second": 0, "value": 299}, {"simulation_second": 300, "value": 300},
    ]
    assert all(x not in json.dumps(record) for x in ("weather_u", "fan_u", "other_sensor", "fan_health"))
    message = Message(role="user", content=json.dumps({"role_input": {"stored_evidence_records": [record]}}))
    scoped = json.loads(_scope_messages((message,), frozenset({"room_sensor"}), context)[0].content)
    assert scoped["role_input"]["stored_evidence_records"] == [record]


@pytest.mark.parametrize("change", ["model", "same_run", "map"])
def test_saved_reference_rejects_wrong_identity(tmp_path, change):
    files, run, _batches, context, _ = paired_files(tmp_path)
    if change == "model":
        run.model_checksum = hash_bytes(b"another_model")
    elif change == "map":
        run.signal_map_checksum = hash_bytes(b"another_map")
    else:
        run.run_id = context.run.run_id
    with pytest.raises(ValueError, match="another run|selected reference run"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")


@pytest.mark.parametrize("change", ["weather", "reference_fault"])
def test_saved_reference_rejects_unmatched_conditions_or_reference_fault(tmp_path, change):
    files, run, _batches, context, save = paired_files(tmp_path)
    schedule = json.loads((tmp_path / "baseline.json").read_text())
    if change == "weather":
        schedule["controls"][0]["value"] += 1
    else:
        schedule["controls"].append({"entity_id": "fan", "quantity": "fan_health", "time_seconds": 0, "value": 0.5})
    checked = save("changed_baseline.json", schedule)
    settings = json.loads((tmp_path / "reference_settings.json").read_text())
    settings["schedule_checksum"] = checked.checksum
    files = files.model_copy(update={"reference_schedule": checked,
                                    "reference_settings": save("changed_settings.json", settings)})
    with pytest.raises(ValueError, match="matched operating"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")


def test_saved_reference_rejects_unavailable_data_and_wrong_run_schedule(tmp_path):
    files, run, _batches, context, save = paired_files(tmp_path)
    context.read_at = "2026-01-01T00:00:00.000000Z"
    with pytest.raises(ValueError, match="no available"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")
    context.read_at = "2026-01-01T00:10:00.000000Z"
    settings = json.loads((tmp_path / "reference_settings.json").read_text())
    settings["run_id"] = "another_run"
    files = files.model_copy(update={"reference_settings": save("wrong_settings.json", settings)})
    with pytest.raises(ValueError, match="bind each run"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")


def test_saved_reference_rejects_wrong_design_file_identity(tmp_path):
    files, run, _batches, context, save = paired_files(tmp_path)
    settings = json.loads((tmp_path / "reference_settings.json").read_text())
    settings["design_checksum"] = run.source.building_hash
    files = files.model_copy(update={"reference_settings": save("wrong_design_settings.json", settings)})
    with pytest.raises(ValueError, match="bind each run"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")


def test_saved_reference_rejects_observations_from_another_run_of_same_building(tmp_path):
    files, run, _, context, save = paired_files(tmp_path)
    observations = json.loads((tmp_path / "reference_observations.json").read_text())
    observations["run_id"] = "another_recorded_run"
    files = files.model_copy(update={
        "reference_observations": save("another_run_observations.json", observations),
    })
    with pytest.raises(ValueError, match="selected reference run"):
        saved_operating_reference_records(files, tmp_path, run, context, exercise_id="building_exercise")
