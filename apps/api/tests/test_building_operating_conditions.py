from pathlib import Path

import pytest
from incident_platform.buildings.design.modelica import DEFAULT_STEP_SECONDS, generate_model
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.simulation.operating_conditions import (
    NORMAL_RUN_NAME,
    OperatingDay,
    prepare_schedules,
)
from incident_platform.buildings.simulation.recording import schedule_inputs
from incident_platform.buildings.simulation.signal_map import (
    OUTDOOR_TEMPERATURE,
    ROOM_HEAT,
    SIGNAL_MAP_FILE,
    SignalMap,
)

_SIMULATION = Path(__file__).resolve().parents[3] / "simulation"
_RUN_SECONDS = 14_400
_REVIEW_DAYS = sorted((_SIMULATION / "building_evaluation").glob("*/*.json"))


def _read_signals(day_file: Path, *, use_operating_inputs: bool) -> SignalMap:
    design = _SIMULATION / day_file.parent.name / "building.json"
    model = generate_model(load_building_spec(design.read_bytes()), use_operating_inputs=use_operating_inputs)
    return SignalMap.model_validate_json(model[SIGNAL_MAP_FILE])


@pytest.mark.parametrize("day_file", _REVIEW_DAYS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_pairs_keep_the_same_weather_and_room_controls(day_file: Path) -> None:
    signals = _read_signals(day_file, use_operating_inputs=True)
    old_signals = _read_signals(day_file, use_operating_inputs=False)
    day = OperatingDay.model_validate_json(day_file.read_bytes())
    schedules = prepare_schedules(day, signals, DEFAULT_STEP_SECONDS, _RUN_SECONDS)
    normal = schedules[NORMAL_RUN_NAME]
    weather = [control for control in normal.controls if control.quantity == OUTDOOR_TEMPERATURE]
    assert len(weather) == _RUN_SECONDS // DEFAULT_STEP_SECONDS
    assert weather[0].value == day.weather[0].temperature_k
    assert weather[-1].value != weather[0].value
    halfway = (day.weather[-2].time_seconds + day.weather[-1].time_seconds) // 2
    mean = (day.weather[-2].temperature_k + day.weather[-1].temperature_k) / 2
    assert weather[halfway // DEFAULT_STEP_SECONDS].value == pytest.approx(mean)
    assert len(schedules) == 4
    assert signals.measurements == old_signals.measurements
    assert {item.quantity for item in signals.inputs} - {item.quantity for item in old_signals.inputs} == {
        OUTDOOR_TEMPERATURE, ROOM_HEAT,
    }
    for name, changes in day.faults.items():
        expected = tuple(sorted((*normal.controls, *changes), key=lambda change: change.time_seconds))
        assert schedules[name].controls == expected
    assert len(schedule_inputs(normal, signals)) == len(weather)


def test_rejects_a_day_with_a_gap_in_weather() -> None:
    day_file = _REVIEW_DAYS[0]
    day = OperatingDay.model_validate_json(day_file.read_bytes())
    incomplete_day = day.model_copy(update={"weather": (day.weather[0], *day.weather[2:])})
    signals = _read_signals(day_file, use_operating_inputs=True)
    with pytest.raises(ValueError, match="readings no more than one hour apart"):
        prepare_schedules(incomplete_day, signals, DEFAULT_STEP_SECONDS, _RUN_SECONDS)
