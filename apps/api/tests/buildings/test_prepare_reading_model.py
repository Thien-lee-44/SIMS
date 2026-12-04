import json
from dataclasses import asdict
from pathlib import Path

import pytest
from incident_platform.buildings.analysis.analysis_sources import SourceFile
from incident_platform.buildings.analysis.measurement_search import SearchSettings
from incident_platform.buildings.analysis.prepare_reading_model import (
    ExplorationInputs,
    prepare_reading_model,
)
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.common.content_hash import hash_bytes


def exploration_files(tmp_path, *, mismatch=None, repeated_target=False):
    def save(name, value):
        data = json.dumps(value).encode()
        (tmp_path / name).write_bytes(data)
        return SourceFile(path=name, checksum=hash_bytes(data))
    design = json.loads((Path(__file__).resolve().parents[4] / "simulation/one_room/building.json").read_text())
    design_file = save("design.json", design)
    building_hash = building_spec_hash(load_building_spec((tmp_path / "design.json").read_bytes()))
    point = {"point": "temperature_y", "entity_id": "room_air_temperature", "quantity": "temperature", "unit": "K"}
    signals = {
        "building_id": design["building_id"], "design_revision": design["design_revision"],
        "building_hash": building_hash, "measurements": [point],
        "inputs": [
            {"point": name, "entity_id": entity, "quantity": quantity, "unit": unit,
             "activation_point": name + "_activate", "applied_point": name + "_applied",
             "min": lower, "max": upper, "normal": normal}
            for name, entity, quantity, unit, lower, upper, normal in [
                ("weather_u", design["building_id"], "outdoor_temperature", "K", 250, 330, 300),
                ("fan_u", "supply_fan", "fan_health", "1", 0, 1, 1),
            ]
        ],
    }
    signal_file = save("signals.json", signals)
    records = []
    for group in range(2):
        sources = ["reference", "alternative"] + (["alternative"] if repeated_target and group == 0 else [])
        for number, source in enumerate(sources):
            identity = f"run_{group}_{number}"
            weather = 300 + group
            fan = 1 if source == "reference" else 0.5
            if group == 0 and source == "alternative" and mismatch == "weather":
                weather += 1
            if group == 0 and source == "reference" and mismatch == "reference":
                fan = 0.5
            replies = [{
                "time": second, "temperature_y": 298 + group + second / 300 + (2 if source == "alternative" else 0),
                "weather_u": weather, "fan_u": fan,
            } for second in (0, 300)]
            recording = {
                "building_id": design["building_id"], "design_revision": design["design_revision"],
                "building_hash": building_hash, "fmu_checksum": hash_bytes(b"independent_model"),
                "signal_map_checksum": signal_file.checksum, "run_id": identity, "step_seconds": 300,
                "frames": [{"time_seconds": r["time"], "readings": [{**point, "value": r["temperature_y"]}]} for r in replies],
            }
            records.append({"group": f"group_{group}", "source_class": source, "files": {
                "recording": save(identity + ".json", recording),
                "replies": save(identity + "_replies.json", replies),
                "signal_map": signal_file, "collection_completed_at": "2026-01-01T00:10:00Z",
            }})
    return ExplorationInputs.model_validate({
        "design": design_file, "policy": save("policy.json", {
            "settings": asdict(SearchSettings(4, 600, 0.25, 0.015, 0.00006)), "extra_read_limit": 2,
        }), "reference_class": "reference", "recordings": records,
    })


def test_prepared_model_retains_paired_values_run_identity_and_multiple_targets(tmp_path):
    inputs = exploration_files(tmp_path, repeated_target=True)
    model = prepare_reading_model(inputs, tmp_path)
    assert model.baseline_source == "reference"
    assert len(model.rows) == 5
    for row in model.rows:
        reference = next(v for v in model.rows if v.run_id == row.reference_run_id)
        assert row.reference_values == reference.values
        assert row.reference_recording_checksum == reference.recording_checksum
    assert "weather_u" not in model.model_dump_json()
    assert "fan_u" not in model.model_dump_json()


@pytest.mark.parametrize("mismatch", ["weather", "reference"])
def test_preparation_rejects_wrong_operating_pair_or_faulty_reference(tmp_path, mismatch):
    with pytest.raises(ValueError, match="matched operating inputs"):
        prepare_reading_model(exploration_files(tmp_path, mismatch=mismatch), tmp_path)
