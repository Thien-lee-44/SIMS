"""Measured values saved from a simulation."""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from incident_platform.buildings.design.components import DesignRecord, Number
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    AIRFLOW_UNIT,
    TEMPERATURE,
    TEMPERATURE_UNIT,
)
from incident_platform.contracts.fields import StableId, reject_duplicates

type Second = Annotated[StrictInt, Field(ge=0)]


def measurement_fits_unit(quantity: str, unit: str | None, value: float) -> bool:
    if quantity == TEMPERATURE:
        return unit == TEMPERATURE_UNIT and value > 0
    return quantity == AIRFLOW and unit == AIRFLOW_UNIT and value >= 0


def measurement_payload(quantity: str, value: float, unit: str) -> dict[str, JsonValue]:
    return {"signal": quantity, "value": value, "unit": unit}


class TelemetryReading(DesignRecord):
    entity_id: StableId
    point: StableId
    quantity: Literal["temperature", "airflow"]
    unit: Literal["K", "kg/s"]
    value: Number

    @model_validator(mode="after")
    def check_unit(self) -> Self:
        if not measurement_fits_unit(self.quantity, self.unit, self.value):
            raise PydanticCustomError("INVALID_READING", "The measurement must match its unit.")
        return self


class TelemetryFrame(DesignRecord):
    time_seconds: Second
    readings: Annotated[tuple[TelemetryReading, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_points(self) -> Self:
        reject_duplicates(tuple(reading.point for reading in self.readings))
        return self


class TelemetryRun(DesignRecord):
    building_id: StableId
    design_revision: Annotated[StrictInt, Field(gt=0)]
    building_hash: BuildingHash
    fmu_checksum: BuildingHash
    signal_map_checksum: BuildingHash
    run_id: StableId
    step_seconds: Annotated[StrictInt, Field(gt=0)]
    frames: Annotated[tuple[TelemetryFrame, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_frames(self) -> Self:
        def point_keys(frame: TelemetryFrame) -> tuple[tuple[str, str, str, str], ...]:
            return tuple(
                (item.point, item.entity_id, item.quantity, item.unit) for item in frame.readings
            )

        expected = point_keys(self.frames[0])
        for index, frame in enumerate(self.frames):
            if frame.time_seconds != index * self.step_seconds or point_keys(frame) != expected:
                raise PydanticCustomError(
                    "INVALID_READING_SERIES", "Readings must keep the same points and step order."
                )
        return self
