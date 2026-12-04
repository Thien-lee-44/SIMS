"""Building objects and the supported simulation components."""

from typing import Annotated, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    model_validator,
)
from pydantic_core import PydanticCustomError

from incident_platform.contracts.fields import StableId, reject_duplicates

INVALID_BUILDING_REFERENCE: Final = "INVALID_BUILDING_REFERENCE"
INVALID_PHYSICAL_TOPOLOGY: Final = "INVALID_PHYSICAL_TOPOLOGY"
ROOM: Final = "room"
MOUNT_UNDER_EQUIPMENT: Final = "under_equipment"
DOOR_KINDS: Final = ("door", "emergency_exit")

type Number = Annotated[StrictFloat, Field(allow_inf_nan=False)]
type Positive = Annotated[StrictFloat, Field(gt=0, allow_inf_nan=False)]
type Nonnegative = Annotated[StrictFloat, Field(ge=0, allow_inf_nan=False)]
type Health = Annotated[StrictFloat, Field(ge=0, le=1, allow_inf_nan=False)]
type Point = tuple[Number, Number]
type Outline = Annotated[tuple[Point, ...], Field(min_length=3)]
type Size = tuple[Positive, Positive, Positive]
type Heading = Literal[0, 90, 180, 270]
type Mount = Literal["floor", "wall", "ceiling", "under_equipment", "doorway"]


class DesignRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Floor(DesignRecord):
    entity_id: StableId
    level: StrictInt
    elevation_m: Number
    height_m: Positive
    slab_depth_m: Positive
    outline_xz_m: Outline


class ThermalRoom(DesignRecord):
    volume_m3: Positive
    heat_capacity_j_per_k: Positive
    outside_heat_transfer_w_per_k: Positive
    initial_temperature_k: Positive
    internal_heat_w: Nonnegative


class Space(DesignRecord):
    entity_id: StableId
    kind: Literal["room", "corridor", "mechanical_room", "stairwell", "elevator_shaft"]
    floor_id: StableId
    outline_xz_m: Outline
    thermal: ThermalRoom | None = None

    @model_validator(mode="after")
    def check_thermal_room(self) -> Self:
        if self.thermal is not None and self.kind != ROOM:
            raise PydanticCustomError(INVALID_PHYSICAL_TOPOLOGY, "Set heating and cooling on a room.")
        return self


class Placement(DesignRecord):
    size_m: Size
    bottom_m: Nonnegative
    heading_degrees: Heading
    mount: Mount
    support_id: StableId | None = None

    @model_validator(mode="after")
    def check_support(self) -> Self:
        if (self.support_id is not None) != (self.mount == MOUNT_UNDER_EQUIPMENT):
            raise PydanticCustomError(
                INVALID_BUILDING_REFERENCE,
                "A part mounted below equipment must name its support.",
            )
        return self


class PlacedObject(DesignRecord):
    entity_id: StableId
    space_id: StableId
    position_xz_m: Point
    placement: Placement


class MapObject(PlacedObject):
    kind: Literal["door", "emergency_exit", "stairs", "elevator", "desk", "chair", "power_panel"]
    connected_space_ids: Annotated[
        tuple[StableId, ...], Field(max_length=2), AfterValidator(reject_duplicates)
    ] = ()

    @model_validator(mode="after")
    def check_connections(self) -> Self:
        if self.connected_space_ids and (
            self.kind in ("desk", "chair", "power_panel")
            or self.space_id in self.connected_space_ids
        ):
            raise PydanticCustomError(
                INVALID_BUILDING_REFERENCE, "An access object must link different spaces."
            )
        return self


class AdjustablePart(DesignRecord):
    entity_id: StableId
    lowest_health: Health
    position_m: tuple[Number, Nonnegative, Number]
    size_m: Size


class AirHandler(PlacedObject):
    kind: Literal["air_handler"]
    rated_airflow_kg_s: Positive
    supply_temperature_k: Positive
    fan: AdjustablePart
    cooling_coil: AdjustablePart


class AirOutlet(PlacedObject):
    kind: Literal["air_outlet"]
    air_handler_id: StableId
    served_room_id: StableId
    rated_airflow_kg_s: Positive


class TemperatureSensor(PlacedObject):
    kind: Literal["temperature_sensor"]
    room_id: StableId
    bias_limit_k: Positive


class AirflowSensor(PlacedObject):
    kind: Literal["airflow_sensor"]
    outlet_id: StableId


type Equipment = Annotated[AirHandler | AirOutlet, Field(discriminator="kind")]
type Sensor = Annotated[TemperatureSensor | AirflowSensor, Field(discriminator="kind")]


class RoomHeatLink(DesignRecord):
    room_ids: tuple[StableId, StableId]
    heat_transfer_w_per_k: Positive
