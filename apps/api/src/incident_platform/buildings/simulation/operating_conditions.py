"""Prepare matched schedules from one weather window and room use plan."""

from itertools import pairwise
from typing import Annotated, Final

from pydantic import StringConstraints

from incident_platform.buildings.design.components import DesignRecord, Number
from incident_platform.buildings.simulation.recording import (
    ControlChange,
    RunSchedule,
    schedule_inputs,
)
from incident_platform.buildings.simulation.signal_map import (
    COOLING_HEALTH,
    FAN_HEALTH,
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    ROOM_HEAT,
    TEMPERATURE_BIAS,
    SignalMap,
)
from incident_platform.buildings.simulation.telemetry import Second

_MAX_WEATHER_GAP_SECONDS: Final = 3600
NORMAL_RUN_NAME: Final = "normal_operation"
RunName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z_]*$", max_length=60, strict=True)]


class WeatherReading(DesignRecord):
    time_seconds: Second
    temperature_k: Number


class OperatingDay(DesignRecord):
    weather: tuple[WeatherReading, ...]
    room_controls: tuple[ControlChange, ...]
    faults: dict[RunName, tuple[ControlChange, ...]]


def _weather_changes(
    readings: tuple[WeatherReading, ...], building_id: str, step: int, duration: int,
) -> tuple[ControlChange, ...]:
    times = tuple(reading.time_seconds for reading in readings)
    if (
        len(times) < 2 or times[0] != 0 or times[-1] != duration
        or any(not 0 < after - before <= _MAX_WEATHER_GAP_SECONDS for before, after in pairwise(times))
    ):
        raise ValueError("Weather must cover the full run, with readings no more than one hour apart.")
    changes: list[ControlChange] = []
    for start, end in pairwise(readings):
        first_step = ((start.time_seconds + step - 1) // step) * step
        for time in range(first_step, end.time_seconds, step):
            share = (time - start.time_seconds) / (end.time_seconds - start.time_seconds)
            value = start.temperature_k + (end.temperature_k - start.temperature_k) * share
            changes.append(ControlChange(
                entity_id=building_id, quantity=OUTDOOR_TEMPERATURE, time_seconds=time, value=value,
            ))
    return tuple(changes)


def prepare_schedules(
    day: OperatingDay, signals: SignalMap, step: int, duration: int,
) -> dict[str, RunSchedule]:
    """Build a normal run and fault runs with the same weather and room controls."""
    if step <= 0 or duration <= 0 or duration % step:
        raise ValueError("The duration must be a whole number of positive simulation steps.")
    weather_port = next((
        point for point in signals.inputs
        if point.entity_id == signals.building_id and point.quantity == OUTDOOR_TEMPERATURE
    ), None)
    if weather_port is None or any(
        not weather_port.min <= reading.temperature_k <= weather_port.max for reading in day.weather
    ):
        raise ValueError("Weather needs a model input and temperatures within its range.")
    if any(change.quantity not in (ROOM_HEAT, OUTLET_OPENING) for change in day.room_controls):
        raise ValueError("Room controls can change heat and outlet opening.")
    if not day.faults or any(
        not changes or any(
            change.quantity not in (FAN_HEALTH, COOLING_HEALTH, TEMPERATURE_BIAS) for change in changes
        )
        for changes in day.faults.values()
    ):
        raise ValueError("A fault must change fan health, cooling health or sensor bias.")
    if NORMAL_RUN_NAME in day.faults:
        raise ValueError("The normal run cannot contain a fault.")
    normal_controls = (
        *_weather_changes(day.weather, signals.building_id, step, duration), *day.room_controls,
    )
    schedules = {
        name: RunSchedule(
            step_seconds=step,
            duration_seconds=duration,
            controls=tuple(sorted((*normal_controls, *fault_controls), key=lambda change: change.time_seconds)),
        )
        for name, fault_controls in ((NORMAL_RUN_NAME, ()), *day.faults.items())
    }
    for schedule in schedules.values():
        schedule_inputs(schedule, signals)
    return schedules
