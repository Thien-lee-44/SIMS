"""Make a scene from the authored floor outlines and object positions."""

from typing import Annotated, Literal

from pydantic import Field, StrictStr, StringConstraints

from incident_platform.buildings.design.components import (
    AirHandler,
    DesignRecord,
    Heading,
    Mount,
    Number,
    Outline,
    Positive,
    Size,
)
from incident_platform.buildings.design.spec import BuildingSpec, DesignAxes
from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.query_model import MapIdentity

type BuildingHash = Annotated[StrictStr, StringConstraints(pattern="^[0-9a-f]{64}$")]


class BuildingSource(DesignRecord):
    building_id: StableId
    design_revision: int
    building_hash: BuildingHash
    map_ref: MapIdentity


class FloorOutline(DesignRecord):
    kind: Literal["floor_outline"]
    outline_xz_m: Outline
    elevation_m: Number
    slab_depth_m: Positive


class SpaceVolume(DesignRecord):
    kind: Literal["space_volume"]
    outline_xz_m: Outline
    elevation_m: Number
    floor_height_m: Positive


class PlacedShape(DesignRecord):
    kind: Literal["placed_object"]
    position_m: tuple[Number, Number, Number]
    size_m: Size
    heading_degrees: Heading
    mount: Mount | Literal["inside_housing"]
    support_id: StableId | None = None
    air_handler_id: StableId | None = None


type SceneShape = Annotated[FloorOutline | SpaceVolume | PlacedShape, Field(discriminator="kind")]


class SceneObject(DesignRecord):
    entity_id: StableId
    floor_id: StableId
    object_kind: StableId
    shape: SceneShape


class BuildingScene(BuildingSource):
    axes: DesignAxes
    objects: tuple[SceneObject, ...]


def build_scene(spec: BuildingSpec, source: BuildingSource) -> BuildingScene:
    floors = {floor.entity_id: floor for floor in spec.floors}
    spaces = {space.entity_id: space for space in spec.spaces}
    objects = [
        SceneObject(
            entity_id=floor.entity_id, floor_id=floor.entity_id, object_kind="floor",
            shape=FloorOutline(
                kind="floor_outline", outline_xz_m=floor.outline_xz_m, elevation_m=floor.elevation_m,
                slab_depth_m=floor.slab_depth_m,
            ),
        )
        for floor in spec.floors
    ]
    for space in spec.spaces:
        floor = floors[space.floor_id]
        objects.append(SceneObject(
            entity_id=space.entity_id, floor_id=floor.entity_id, object_kind=space.kind,
            shape=SpaceVolume(
                kind="space_volume",
                outline_xz_m=space.outline_xz_m,
                elevation_m=floor.elevation_m,
                floor_height_m=floor.height_m,
            ),
        ))

    for item in (*spec.objects, *spec.equipment, *spec.sensors):
        floor = floors[spaces[item.space_id].floor_id]
        x, z = item.position_xz_m
        placement = item.placement
        bottom = floor.elevation_m + placement.bottom_m
        objects.append(SceneObject(
            entity_id=item.entity_id, floor_id=floor.entity_id, object_kind=item.kind,
            shape=PlacedShape(
                kind="placed_object", position_m=(x, bottom, z), size_m=placement.size_m,
                heading_degrees=placement.heading_degrees, mount=placement.mount,
                support_id=placement.support_id,
            ),
        ))
        if isinstance(item, AirHandler):
            for part, kind in ((item.fan, "supply_fan"), (item.cooling_coil, "cooling_coil")):
                part_x, part_y, part_z = part.position_m
                dx, dz = _turn(part_x, part_z, placement.heading_degrees)
                objects.append(SceneObject(
                    entity_id=part.entity_id, floor_id=floor.entity_id, object_kind=kind,
                    shape=PlacedShape(
                        kind="placed_object", position_m=(x + dx, bottom + part_y, z + dz),
                        size_m=part.size_m, heading_degrees=placement.heading_degrees,
                        mount="inside_housing", air_handler_id=item.entity_id,
                    ),
                ))

    return BuildingScene(
        building_id=source.building_id,
        design_revision=source.design_revision,
        building_hash=source.building_hash,
        map_ref=source.map_ref,
        axes=spec.axes,
        objects=tuple(objects),
    )


def _turn(x: float, z: float, heading: Heading) -> tuple[float, float]:
    match heading:
        case 0:
            return x, z
        case 90:
            return -z, x
        case 180:
            return -x, -z
        case 270:
            return z, -x
