"""Describe readings from named points on a shared simulation clock."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, StrictInt, model_validator

from incident_platform.buildings.design.components import DesignRecord, Number
from incident_platform.buildings.design.scene import BuildingHash, BuildingSource
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    FRACTION_UNIT,
    OUTDOOR_TEMPERATURE,
    OUTLET_OPENING,
    ROOM_HEAT,
    TEMPERATURE,
)
from incident_platform.buildings.simulation.telemetry import Second, measurement_fits_unit
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.timestamps import UtcTimestamp


class ReadingKind(StrEnum):
    TEMPERATURE = TEMPERATURE
    AIRFLOW = AIRFLOW
    FAN_SETTING = "fan_setting"
    FAN_OVERRIDE = "fan_override"


class PointReading(DesignRecord):
    entity_id: StableId
    point: StableId
    kind: ReadingKind
    unit: str | None
    value: Number

    @model_validator(mode="after")
    def check_value(self) -> Self:
        if self.kind == ReadingKind.FAN_SETTING:
            fits = self.unit == FRACTION_UNIT and 0 <= self.value <= 1
        elif self.kind == ReadingKind.FAN_OVERRIDE:
            fits = self.unit is None and self.value in (0, 1)
        else:
            fits = measurement_fits_unit(self.kind, self.unit, self.value)
        if not fits:
            raise ValueError("The reading must fit its unit and range.")
        return self


def now_utc() -> datetime:
    return datetime.now(UTC)


class BuildingRun(DesignRecord):
    run_id: StableId
    source: BuildingSource
    source_id: StableId
    signal_map_checksum: BuildingHash
    model_checksum: BuildingHash
    origin: UtcTimestamp
    step_seconds: Annotated[StrictInt, Field(gt=0)]
    collect_every_seconds: Annotated[StrictInt, Field(gt=0)]

    def observed_at(self, second: int) -> datetime:
        return datetime.fromisoformat(self.origin) + timedelta(seconds=second)


class OperatingQuantity(StrEnum):
    OUTLET_OPENING = OUTLET_OPENING
    OUTDOOR_TEMPERATURE = OUTDOOR_TEMPERATURE
    ROOM_HEAT = ROOM_HEAT


class OperatingReading(DesignRecord):
    entity_id: StableId
    point: StableId
    quantity: OperatingQuantity
    unit: str
    value: Number
    applied_at_second: Second

    @model_validator(mode="after")
    def check_operating_value(self) -> Self:
        if self.quantity == OperatingQuantity.OUTLET_OPENING:
            valid = self.unit == "1" and 0 <= self.value <= 1
        elif self.quantity == OperatingQuantity.OUTDOOR_TEMPERATURE:
            valid = self.unit == "K" and self.value > 0
        else:
            valid = self.unit == "W" and self.value >= 0
        if not valid:
            raise ValueError("The published operating value must fit its quantity and unit.")
        return self


class ObservationBatch(DesignRecord):
    simulation_second: Second
    received_at: UtcTimestamp
    readings: Annotated[tuple[PointReading, ...], Field(min_length=1)]
    operating: tuple[OperatingReading, ...] = ()

    @model_validator(mode="after")
    def check_points(self) -> Self:
        reject_duplicates(tuple(value.point for value in self.readings))
        reject_duplicates(tuple(value.point for value in self.operating))
        if any(value.applied_at_second > self.simulation_second for value in self.operating):
            raise ValueError("An operating observation cannot describe a future command.")
        return self
