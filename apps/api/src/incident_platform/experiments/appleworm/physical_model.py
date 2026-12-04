"""Calculate room temperatures and airflow from the study building design."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .files import read_object

FloatArray = NDArray[np.float64]
# SciPy is loaded through the same typed optional-library interface as other study code.
_matrix_exponential = cast(Callable[[FloatArray], FloatArray], import_module("scipy.linalg").expm)
STEP_SECONDS = 300
AIR_HEAT_CAPACITY = 1006.0
TEMPERATURE_NOISE = 0.12
FLOW_NOISE = 0.012
FRAME_COUNT = 24
NORMAL, SCHEDULE, FAN, OUTLET, ALL_OUTLETS, COOLING, SENSOR = (
    "normal",
    "scheduled fan change",
    "fan",
    "one outlet",
    "all outlets",
    "cooling",
    "temperature sensor",
)


class OfficeModel:
    def __init__(self, design_path: Path) -> None:
        design = read_object(design_path)
        rooms = [space for space in design["spaces"] if "thermal" in space]
        self.rooms: list[str] = [room["entity_id"] for room in rooms]
        self.outside: float = design["outdoor_temperature_k"]
        handlers = [item for item in design["equipment"] if item["kind"] == "air_handler"]
        self.handlers: list[str] = [handler["entity_id"] for handler in handlers]
        self.supply = np.array([handler["supply_temperature_k"] for handler in handlers])
        outlets = {
            item["served_room_id"]: item
            for item in design["equipment"]
            if item["kind"] == "air_outlet"
        }
        self.rated_flow = np.array([outlets[room]["rated_airflow_kg_s"] for room in self.rooms])
        self.room_handler = np.array(
            [self.handlers.index(outlets[room]["air_handler_id"]) for room in self.rooms]
        )
        self.capacity, self.outside_link, self.initial, self.load = (
            np.array([room["thermal"][key] for room in rooms])
            for key in (
                "heat_capacity_j_per_k",
                "outside_heat_transfer_w_per_k",
                "initial_temperature_k",
                "internal_heat_w",
            )
        )
        self.links = np.zeros((len(rooms), len(rooms)))
        for link in design.get("room_heat_links", []):
            left, right = map(self.rooms.index, link["room_ids"])
            self.links[left, right] = self.links[right, left] = link["heat_transfer_w_per_k"]
        sensors = [item for item in design["sensors"] if item["kind"] == "temperature_sensor"]
        self.temp_room = np.array([self.rooms.index(sensor["room_id"]) for sensor in sensors])
        self.temp_names: list[str] = [sensor["entity_id"] for sensor in sensors]
        flows = {
            item["outlet_id"]: item["entity_id"]
            for item in design["sensors"]
            if item["kind"] == "airflow_sensor"
        }
        self.names = self.temp_names + [flows[outlets[room]["entity_id"]] for room in self.rooms]
        self.noise = np.array([TEMPERATURE_NOISE] * len(sensors) + [FLOW_NOISE] * len(rooms))

    def build_step(
        self,
        outside: float,
        load: FloatArray,
        fan: FloatArray,
        opening: FloatArray,
        cooling: FloatArray,
        step_seconds: int = STEP_SECONDS,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        flow = self.rated_flow * fan[self.room_handler] * opening
        supply = outside + (self.supply - outside) * cooling
        transfer = AIR_HEAT_CAPACITY * flow
        matrix = (
            self.links - np.diag(self.links.sum(axis=1) + self.outside_link + transfer)
        ) / self.capacity[:, None]
        target = np.linalg.solve(
            matrix,
            -(self.outside_link * outside + load + transfer * supply[self.room_handler])
            / self.capacity,
        )
        return _matrix_exponential(matrix * step_seconds), target, flow

    def make_path(
        self,
        kind: str,
        location: int,
        strength: float,
        start: int,
        end: int,
        outside: float,
        load: FloatArray,
        initial: FloatArray,
        *,
        step_seconds: int = STEP_SECONDS,
        frame_count: int = FRAME_COUNT,
    ) -> tuple[FloatArray, FloatArray]:
        fan = np.ones(len(self.handlers))
        opening = np.ones(len(self.rooms))
        cooling = np.ones(len(self.handlers))
        normal = self.build_step(outside, load, fan, opening, cooling, step_seconds)
        bias = np.zeros(len(self.temp_room))
        if kind in (FAN, SCHEDULE):
            fan[location] = strength
        elif kind == OUTLET:
            opening[location] = strength
        elif kind == ALL_OUTLETS:
            opening[self.room_handler == location] = strength
        elif kind == COOLING:
            cooling[location] = strength
        elif kind == SENSOR:
            bias[location] = strength
        elif kind != NORMAL:
            raise ValueError("The study does not define this fault mechanism.")
        changed = self.build_step(outside, load, fan, opening, cooling, step_seconds)
        physical, reports = [], []
        temperature = initial.copy()
        for frame in range(frame_count):
            active = start <= frame < end
            transition, target, flow = changed if active else normal
            temperature = target + transition @ (temperature - target)
            physical.append(np.r_[temperature, flow])
            reports.append(np.r_[temperature[self.temp_room] + (bias if active else 0), flow])
        return np.array(physical), np.array(reports)


def physical_impact(model: OfficeModel, residual: FloatArray) -> list[list[str]]:
    temperatures, flows = np.split(residual, [len(model.rooms)], axis=1)
    return [
        [room for room, hit in zip(model.rooms, row, strict=True) if hit]
        for row in (np.abs(temperatures) > 0.45) | (np.abs(flows) > 0.055)
    ]
