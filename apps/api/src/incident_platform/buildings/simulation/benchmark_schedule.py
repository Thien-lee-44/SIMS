"""Choose one onset while keeping scenario controls out of detection and analysis."""

from dataclasses import dataclass
from random import Random

from incident_platform.buildings.simulation.recording import RunSchedule, schedule_inputs
from incident_platform.buildings.simulation.signal_map import (
    COOLING_HEALTH,
    FAN_HEALTH,
    TEMPERATURE_BIAS,
    SignalMap,
)

_FAULT_INPUTS = frozenset((FAN_HEALTH, COOLING_HEALTH, TEMPERATURE_BIAS))
MAX_ONSET_SECONDS = 180


@dataclass(frozen=True)
class OnsetWindow:
    first_second: int
    last_second: int

    def choices(self, step_seconds: int) -> tuple[int, ...]:
        if not 0 < self.first_second <= self.last_second <= MAX_ONSET_SECONDS:
            raise ValueError("Choose a positive onset window ending within three minutes.")
        if step_seconds <= 0:
            raise ValueError("Choose a positive communication step.")
        first = ((self.first_second + step_seconds - 1) // step_seconds) * step_seconds
        # The simulator receives a control when collection advances the following step.
        choices = tuple(range(first, self.last_second - step_seconds + 1, step_seconds))
        if len(choices) < 2:
            raise ValueError("The onset window needs multiple eligible communication steps.")
        return choices


def normal_schedule(schedule: RunSchedule) -> RunSchedule:
    return schedule.model_copy(update={
        "controls": tuple(change for change in schedule.controls if change.quantity not in _FAULT_INPUTS),
    })


def randomize_onset(
    schedule: RunSchedule, signals: SignalMap, *, step_seconds: int,
    duration_seconds: int, window: OnsetWindow, seed: int,
) -> tuple[RunSchedule, int | None]:
    ports = {(point.entity_id, point.quantity): point for point in signals.inputs}
    faults = tuple(change for change in schedule.controls if change.quantity in _FAULT_INPUTS)
    starts = tuple(change.time_seconds for change in faults
                   if change.value != ports[change.entity_id, change.quantity].normal)
    onset = Random(seed).choice(window.choices(step_seconds)) if starts else None
    shift = onset - min(starts) if onset is not None else 0
    controls = tuple(change.model_copy(update={"time_seconds": second})
                     for change in schedule.controls
                     if 0 <= (second := change.time_seconds + (
                         shift if change.quantity in _FAULT_INPUTS else 0
                     )) < duration_seconds)
    result = RunSchedule(step_seconds=step_seconds, duration_seconds=duration_seconds, controls=controls)
    schedule_inputs(result, signals)
    return result, onset
