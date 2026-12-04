"""Bind the named BOPTEST points to objects in the building design."""

from typing import Annotated, Final, Self

from pydantic import Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from incident_platform.buildings.design.components import DesignRecord, Number
from incident_platform.contracts.fields import StableId, reject_duplicates

SIGNAL_MAP_FILE: Final = "signal_map.json"
FAN_HEALTH: Final = "fan_health"
COOLING_HEALTH: Final = "cooling_health"
OUTLET_OPENING: Final = "outlet_opening"
TEMPERATURE_BIAS: Final = "temperature_bias"
OUTDOOR_TEMPERATURE: Final = "outdoor_temperature"
ROOM_HEAT: Final = "room_heat"
POWER_UNIT: Final = "W"
AIRFLOW: Final = "airflow"
TEMPERATURE: Final = "temperature"
AIRFLOW_UNIT: Final = "kg/s"
TEMPERATURE_UNIT: Final = "K"
FRACTION_UNIT: Final = "1"


class MeasurementPoint(DesignRecord):
    entity_id: StableId
    quantity: StableId
    point: StableId
    unit: str


class InputPoint(MeasurementPoint):
    activation_point: StableId
    applied_point: StableId
    min: Number
    max: Number
    normal: Number

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if not self.min <= self.normal <= self.max:
            raise PydanticCustomError("INVALID_SIGNAL_RANGE", "The normal value must fit its range.")
        return self


class SignalMap(DesignRecord):
    building_id: StableId
    design_revision: Annotated[StrictInt, Field(gt=0)]
    building_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    measurements: tuple[MeasurementPoint, ...]
    inputs: tuple[InputPoint, ...]

    @model_validator(mode="after")
    def check_names(self) -> Self:
        reject_duplicates((
            "time", *(item.point for item in self.measurements),
            *(name for item in self.inputs
              for name in (item.point, item.activation_point, item.applied_point)),
        ))
        return self
