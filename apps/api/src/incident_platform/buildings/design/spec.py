"""Read checked JSON that describes a building and its simulation inputs."""

from itertools import chain
from math import fsum, isclose
from typing import Annotated, Final, Literal, Never, Self

from pydantic import Field, StrictInt, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from incident_platform.buildings.design.components import (
    INVALID_BUILDING_REFERENCE,
    INVALID_PHYSICAL_TOPOLOGY,
    AirflowSensor,
    AirHandler,
    AirOutlet,
    DesignRecord,
    Equipment,
    Floor,
    MapObject,
    Number,
    Positive,
    RoomHeatLink,
    Sensor,
    Space,
    TemperatureSensor,
)
from incident_platform.buildings.design.geometry import check_geometry
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER, strict_json_loads

UNSUPPORTED_COMPONENT: Final = "UNSUPPORTED_COMPONENT"


class DesignUnits(DesignRecord):
    length: Literal["m"]
    temperature: Literal["K"]
    time: Literal["s"]


class DesignAxes(DesignRecord):
    horizontal_axes: tuple[Literal["x"], Literal["z"]]
    vertical_axis: Literal["y"]
    origin_m: tuple[Number, Number, Number]


class BuildingSpec(DesignRecord):
    building_id: StableId
    design_revision: Annotated[StrictInt, Field(gt=0, le=MAX_SAFE_INTEGER)]
    units: DesignUnits
    axes: DesignAxes
    outdoor_temperature_k: Positive
    floors: Annotated[tuple[Floor, ...], Field(min_length=1)]
    spaces: Annotated[tuple[Space, ...], Field(min_length=1)]
    objects: tuple[MapObject, ...] = ()
    equipment: tuple[Equipment, ...] = ()
    sensors: tuple[Sensor, ...] = ()
    room_heat_links: tuple[RoomHeatLink, ...] = ()

    @model_validator(mode="after")
    def check_building(self) -> Self:
        placed = (*self.objects, *self.equipment, *self.sensors)
        handlers = {item.entity_id: item for item in self.equipment if isinstance(item, AirHandler)}
        outlets = {item.entity_id: item for item in self.equipment if isinstance(item, AirOutlet)}
        floors = {item.entity_id for item in self.floors}
        spaces = {item.entity_id for item in self.spaces}
        rooms = {item.entity_id for item in self.spaces if item.thermal is not None}

        reject_duplicates((
            self.building_id,
            *(item.entity_id for item in chain(self.floors, self.spaces, placed)),
            *(part.entity_id for handler in handlers.values()
              for part in (handler.fan, handler.cooling_coil)),
        ))
        reject_duplicates(tuple(floor.level for floor in self.floors))
        for space in self.spaces:
            if space.floor_id not in floors:
                _bad_reference(space.entity_id)
        for item in placed:
            if item.space_id not in spaces:
                _bad_reference(item.entity_id)
        for item in self.objects:
            if not spaces.issuperset(item.connected_space_ids):
                _bad_reference(item.entity_id)

        self._check_simulation(handlers, outlets, rooms)
        check_geometry(self.floors, self.spaces, placed)
        return self

    def _check_simulation(
        self, handlers: dict[str, AirHandler], outlets: dict[str, AirOutlet], rooms: set[str]
    ) -> None:
        room_outlets: set[str] = set()
        for outlet in outlets.values():
            if outlet.air_handler_id not in handlers or outlet.served_room_id not in rooms:
                _bad_reference(outlet.entity_id)
            if outlet.served_room_id in room_outlets:
                raise PydanticCustomError(
                    INVALID_PHYSICAL_TOPOLOGY, "A simulated room must have exactly one air outlet."
                )
            room_outlets.add(outlet.served_room_id)
        if rooms != room_outlets:
            raise PydanticCustomError(
                INVALID_PHYSICAL_TOPOLOGY, "A simulated room must have exactly one air outlet."
            )

        for handler in handlers.values():
            served = [item for item in outlets.values() if item.air_handler_id == handler.entity_id]
            flow = fsum(item.rated_airflow_kg_s for item in served)
            rated = handler.rated_airflow_kg_s
            if not served or (flow > rated and not isclose(flow, rated)):
                raise PydanticCustomError(
                    INVALID_PHYSICAL_TOPOLOGY,
                    "The outlets must use available airflow from {entity}.",
                    {"entity": handler.entity_id},
                )
        for sensor in self.sensors:
            if isinstance(sensor, TemperatureSensor) and sensor.room_id not in rooms:
                _bad_reference(sensor.entity_id)
            if isinstance(sensor, AirflowSensor) and sensor.outlet_id not in outlets:
                _bad_reference(sensor.entity_id)
        heat_pairs: set[frozenset[str]] = set()
        for link in self.room_heat_links:
            pair = frozenset(link.room_ids)
            if len(pair) != 2 or not pair <= rooms or pair in heat_pairs:
                raise PydanticCustomError(
                    INVALID_PHYSICAL_TOPOLOGY, "Each heat link must join a different pair of rooms."
                )
            heat_pairs.add(pair)


def _bad_reference(entity_id: str) -> Never:
    raise PydanticCustomError(
        INVALID_BUILDING_REFERENCE,
        "The references for {entity} must point to objects of the required kind.",
        {"entity": entity_id},
    )


def load_building_spec(data: bytes) -> BuildingSpec:
    document = strict_json_loads(data)
    try:
        return BuildingSpec.model_validate(document)
    except ValidationError as exc:
        if any(issue["type"] == "union_tag_invalid" for issue in exc.errors()):
            raise ValueError(f"{UNSUPPORTED_COMPONENT}: use a supported equipment or sensor kind.") from exc
        raise


def building_spec_hash(spec: BuildingSpec) -> str:
    return hash_bytes(write_model_json(spec))
