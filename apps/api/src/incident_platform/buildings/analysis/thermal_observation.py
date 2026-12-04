"""RC thermal balance and a finite library of possible trajectories."""
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

class Cause(StrEnum):
    HEALTHY = "normal_operation"
    COOLING = "reduced_cooling_delivery"
    FLOW = "reduced_air_delivery"
    BIAS_A = "first_sensor_bias"
    BIAS_B = "second_sensor_bias"
    LOAD = "unexplained_heat_gain"
    OUTSIDE = "outside_model"

SENSOR_BIAS_CAUSES = (Cause.BIAS_A, Cause.BIAS_B)
ROOM_CONDITION_CAUSES = (Cause.FLOW, Cause.COOLING, Cause.LOAD)


@dataclass(frozen=True)
class Room:
    capacity: float
    conductance: float
    heat: float
    flow: float
    supply: float
    outside: float
    initial: float

@dataclass(frozen=True)
class OperatingChange:
    second: int
    opening: float
    heat_fraction: float
    outdoor_temperature: float | None = None

@dataclass(frozen=True)
class Hypothesis:
    cause: Cause
    onset: int
    severity: float
    room: Room

CHANNELS = ("room_temperature_a", "room_temperature_b", "supply_mass_flow")


def trajectory(hypothesis: Hypothesis, commands: tuple[OperatingChange, ...], times: tuple[int, ...]) -> FloatArray:
    room = hypothesis.room
    temperature = room.initial
    output = []
    changes = {c.second: c for c in commands}
    opening, heat_fraction = 1.0, 1.0
    outside = room.outside
    previous = 0
    for second in times:
        # Split integration at commands and latent onset, not at evaluation labels.
        boundaries = sorted({previous, second, *(t for t in changes if previous <= t <= second),
                             *([hypothesis.onset] if previous <= hypothesis.onset <= second else [])})
        for start, end in pairwise(boundaries):
            if start in changes:
                opening, heat_fraction = changes[start].opening, changes[start].heat_fraction
                outdoor = changes[start].outdoor_temperature
                if outdoor is not None:
                    outside = outdoor
            active = start >= hypothesis.onset
            flow = room.flow * opening
            supply, heat = room.supply, room.heat * heat_fraction
            if active and hypothesis.cause == Cause.FLOW:
                flow *= hypothesis.severity
            if active and hypothesis.cause == Cause.COOLING:
                supply = outside + (room.supply - outside) * hypothesis.severity
            if active and hypothesis.cause == Cause.LOAD:
                heat += hypothesis.severity
            conductance = room.conductance + 1005.0 * flow
            equilibrium = (room.conductance * outside + heat + 1005.0 * flow * supply) / conductance
            temperature = equilibrium + (temperature-equilibrium)*np.exp(-(end-start)*conductance/room.capacity)
        if second in changes:
            opening, heat_fraction = changes[second].opening, changes[second].heat_fraction
            outdoor = changes[second].outdoor_temperature
            if outdoor is not None:
                outside = outdoor
        active = second >= hypothesis.onset
        flow = room.flow * opening * (hypothesis.severity if active and hypothesis.cause == Cause.FLOW else 1)
        output.append((temperature + (hypothesis.severity if active and hypothesis.cause == Cause.BIAS_A else 0),
                       temperature + (hypothesis.severity if active and hypothesis.cause == Cause.BIAS_B else 0), flow))
        previous = second
    return np.asarray(output, dtype=float)
