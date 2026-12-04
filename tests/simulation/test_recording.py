"""Check schedule admission and the separation of readings from controls."""

from pathlib import Path

import pytest
from incident_platform.buildings.design.modelica import generate_model
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.simulation.recording import (
    ControlChange,
    ProvisionedCase,
    RunSchedule,
    record_run,
    schedule_inputs,
)
from incident_platform.buildings.simulation.signal_map import FAN_HEALTH, TEMPERATURE, SignalMap
from incident_platform.common.json_bytes import write_model_json
from pydantic import JsonValue

_SAMPLE = Path(__file__).resolve().parents[2] / "simulation/one_room/building.json"


def _points() -> SignalMap:
    spec = load_building_spec(_SAMPLE.read_bytes())
    return SignalMap.model_validate_json(generate_model(spec)["signal_map.json"])


class SampleSimulator:
    def __init__(self, signals: SignalMap) -> None:
        self.signals = signals
        self.time = 0
        self.calls: list[dict[str, JsonValue]] = []

    def initialize(self) -> dict[str, JsonValue]:
        return self.sample()

    def step_seconds(self) -> float:
        return 300

    def measurements(self) -> dict[str, JsonValue]:
        return {item.point: {"Unit": item.unit} for item in self.signals.measurements}

    def inputs(self) -> dict[str, JsonValue]:
        inputs: dict[str, JsonValue] = {}
        for control in self.signals.inputs:
            inputs[control.point] = {
                "Unit": control.unit, "Minimum": control.min, "Maximum": control.max,
            }
            inputs[control.activation_point] = {"Unit": None}
        return inputs

    def sample(self) -> dict[str, JsonValue]:
        return {
            "time": self.time,
            "private_model_state": 1,
            **{item.point: 298.0 if item.quantity == TEMPERATURE else 0.4 for item in self.signals.measurements},
        }

    def advance(self, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        self.calls.append(dict(inputs))
        self.time += 300
        return self.sample()


def test_record_repeats_active_settings_and_saves_only_measurements() -> None:
    signals = _points()
    fan = next(item for item in signals.inputs if item.quantity == FAN_HEALTH)
    schedule = RunSchedule(
        step_seconds=300, duration_seconds=900,
        controls=(ControlChange(
            entity_id=fan.entity_id, quantity=fan.quantity, time_seconds=300, value=0.4,
        ),),
    )
    simulator = SampleSimulator(signals)
    received: list[dict[str, JsonValue]] = []
    report = record_run(
        simulator, signals, schedule, controls=schedule_inputs(schedule, signals),
        case=ProvisionedCase(testcase="sample_office", fmu_checksum="a" * 64),
        signal_checksum="b" * 64, run_id="office_air_readings", received=received,
    )
    assert simulator.calls == [
        {}, {fan.point: 0.4, fan.activation_point: True}, {fan.point: 0.4, fan.activation_point: True},
    ]
    assert [frame.time_seconds for frame in report.frames] == [0, 300, 600, 900]
    output = write_model_json(report)
    assert b"private_model_state" not in output
    assert fan.point.encode() not in output
    assert all(item["private_model_state"] == 1 for item in received)


@pytest.mark.parametrize(
    ("change_time", "value", "match"),
    [(123, 0.4, "start of"), (900, 0.4, "start of"), (300, 1.5, "allowed range")],
)
def test_check_rejects_controls_outside_the_schedule_or_range(
    change_time: int, value: float, match: str,
) -> None:
    signals = _points()
    fan = next(item for item in signals.inputs if item.quantity == FAN_HEALTH)
    schedule = RunSchedule(
        step_seconds=300, duration_seconds=900,
        controls=(ControlChange(
            entity_id=fan.entity_id, quantity=fan.quantity, time_seconds=change_time, value=value,
        ),),
    )
    with pytest.raises(ValueError, match=match):
        schedule_inputs(schedule, signals)
