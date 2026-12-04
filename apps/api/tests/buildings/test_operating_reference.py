import json
from types import SimpleNamespace

import pytest
from incident_platform.buildings.analysis.analysis_sources import SourceFile
from incident_platform.buildings.analysis.operating_reference import (
    OperatingReferenceFiles,
    operating_reference_records,
)
from incident_platform.buildings.analysis.request_context import _scope_messages
from incident_platform.common.content_hash import hash_bytes
from incident_platform.inference.model import Message


def reference_files(tmp_path):
    building_hash, model_hash = hash_bytes(b"building"), hash_bytes(b"model")
    signals = {
        "building_id": "office", "design_revision": 1, "building_hash": building_hash,
        "inputs": [{"entity_id": "fan", "quantity": "fan_health", "point": "fan_u",
                    "activation_point": "fan_activate", "applied_point": "fan_y",
                    "min": 0.2, "max": 1, "normal": 1, "unit": "1"}],
        "measurements": [
            {"entity_id": entity, "point": point, "quantity": "temperature", "unit": "K"}
            for entity, point in (("room_sensor", "room_y"), ("other_sensor", "other_y"))
        ],
    }
    def save(name, value):
        raw = json.dumps(value).encode()
        (tmp_path / name).write_bytes(raw)
        return SourceFile(path=name, checksum=hash_bytes(raw))
    signal_file = save("signals.json", signals)
    replies = [{"time": time, "room_y": 298 + time/300, "other_y": 302,
                "fan_u": 1 if time <= 300 else 0.5}
               for time in (0, 300, 600)]
    run = {
        "building_id": "office", "design_revision": 1, "building_hash": building_hash,
        "fmu_checksum": model_hash, "signal_map_checksum": signal_file.checksum,
        "run_id": "independent_recording", "step_seconds": 300,
        "frames": [{"time_seconds": reply["time"], "readings": [
            {**point, "value": reply[point["point"]]} for point in signals["measurements"]
        ]} for reply in replies],
    }
    files = OperatingReferenceFiles(
        recording=save("recording.json", run), replies=save("replies.json", replies),
        signal_map=signal_file, collection_completed_at="2026-01-01T00:01:00Z",
    )
    context = SimpleNamespace(
        run=SimpleNamespace(run_id="building_current", model_checksum=model_hash,
                            signal_map_checksum=signal_file.checksum,
                            source=SimpleNamespace(building_id="office", design_revision=1,
                                                   building_hash=building_hash)),
        read_at="2026-01-01T00:10:00.000000Z", through_simulation_second=300,
        paths=(SimpleNamespace(point="room_y", entity_id="room_sensor"),),
        history=tuple(SimpleNamespace(simulation_second=t) for t in (0, 300)),
        latest=(),
    )
    return files, context


def test_reference_reaches_role_material_without_other_rooms_controls_or_future(tmp_path):
    files, context = reference_files(tmp_path)
    records = operating_reference_records(files, tmp_path, context, exercise_id="building_exercise")
    assert len(records) == 1
    record = records[0].model_dump(mode="json")
    assert record["payload"]["readings"] == [
        {"simulation_second": 0, "value": 298.0},
        {"simulation_second": 300, "value": 299.0},
    ]
    assert record["payload"]["unit"] == "K"
    assert record["payload"]["measurement_role"] == "independent_operating_reference"
    text = json.dumps(record)
    assert all(word not in text for word in ("fan_u", "fan_activate", "other_sensor", "expected_answer"))
    message = Message(role="user", content=json.dumps({
        "role_input": {"stored_evidence_records": [record]},
        "verification_material": {"evidence": [record]},
    }))
    result = json.loads(_scope_messages((message,), frozenset({"room_sensor"}), context)[0].content)
    assert result["role_input"]["stored_evidence_records"] == [record]
    assert result["verification_material"]["evidence"] == [record]


def test_reference_rejects_changed_model_late_collection_and_non_nominal_window(tmp_path):
    files, context = reference_files(tmp_path)
    context.run.model_checksum = hash_bytes(b"different model")
    with pytest.raises(ValueError, match="match this building"):
        operating_reference_records(files, tmp_path, context, exercise_id="building_exercise")
    context.run.model_checksum = hash_bytes(b"model")
    with pytest.raises(ValueError, match="not available"):
        operating_reference_records(files.model_copy(update={
            "collection_completed_at": "2026-01-01T00:11:00.000000Z",
        }), tmp_path, context, exercise_id="building_exercise")
    context.through_simulation_second = 600
    with pytest.raises(ValueError, match="nominal input"):
        operating_reference_records(files, tmp_path, context, exercise_id="building_exercise")


def test_reference_rejects_values_not_present_in_original_replies(tmp_path):
    files, context = reference_files(tmp_path)
    value = json.loads((tmp_path / "recording.json").read_text())
    value["frames"][1]["readings"][0]["value"] += 1
    raw = json.dumps(value).encode()
    (tmp_path / "recording.json").write_bytes(raw)
    changed = files.model_copy(update={
        "recording": SourceFile(path="recording.json", checksum=hash_bytes(raw)),
    })
    with pytest.raises(ValueError, match="original simulator replies"):
        operating_reference_records(changed, tmp_path, context, exercise_id="building_exercise")
