"""Check building outlines, occupied volumes and mounting surfaces."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import isfinite
from typing import Final

from pydantic_core import PydanticCustomError
from shapely.geometry import LineString, Polygon, box

from incident_platform.buildings.design.components import (
    DOOR_KINDS,
    MOUNT_UNDER_EQUIPMENT,
    AdjustablePart,
    AirHandler,
    AirOutlet,
    Floor,
    Heading,
    MapObject,
    Outline,
    PlacedObject,
    Point,
    Size,
    Space,
)

INVALID_BUILDING_GEOMETRY: Final = "INVALID_BUILDING_GEOMETRY"

_GEOMETRY_TOLERANCE_M: Final = 1e-9
_GEOMETRY_TOLERANCE_AREA: Final = _GEOMETRY_TOLERANCE_M**2


def _error(message: str, **context: str) -> PydanticCustomError:
    return PydanticCustomError(INVALID_BUILDING_GEOMETRY, message, context)


def _polygon(outline: Outline, entity_id: str) -> Polygon:
    polygon = Polygon(outline)
    if not polygon.is_valid or not isfinite(polygon.area) or polygon.area <= 0:
        raise _error("The outline for {entity} must enclose a valid area.", entity=entity_id)
    return polygon


def _same_surface(first: float, second: float) -> bool:
    return abs(first - second) <= _GEOMETRY_TOLERANCE_M


def _overlap(first_min: float, first_max: float, second_min: float, second_max: float) -> float:
    return min(first_max, second_max) - max(first_min, second_min)


@dataclass(frozen=True, slots=True)
class _Box:
    footprint: Polygon
    bottom: float
    top: float

    def intersects(self, other: "_Box") -> bool:
        min_x, min_z, max_x, max_z = self.footprint.bounds
        other_min_x, other_min_z, other_max_x, other_max_z = other.footprint.bounds
        return all(
            overlap > _GEOMETRY_TOLERANCE_M
            for overlap in (
                _overlap(min_x, max_x, other_min_x, other_max_x),
                _overlap(self.bottom, self.top, other.bottom, other.top),
                _overlap(min_z, max_z, other_min_z, other_max_z),
            )
        )

    def holds_footprint(self, other: "_Box") -> bool:
        return self.footprint.buffer(_GEOMETRY_TOLERANCE_M).covers(other.footprint)


def horizontal_footprint(x: float, z: float, size: Size, heading: Heading) -> Polygon:
    """Place the width and depth around the authored center on the floor plane."""
    width, _, depth = size
    if heading in (90, 270):
        width, depth = depth, width
    min_x, max_x = x - width / 2, x + width / 2
    min_z, max_z = z - depth / 2, z + depth / 2
    if not all(isfinite(value) for value in (min_x, max_x, min_z, max_z)) or not (
        min_x < max_x and min_z < max_z
    ):
        raise ValueError("The width, depth and center must form a valid footprint.")
    return box(min_x, min_z, max_x, max_z)


def _centered_box(
    position: Point, bottom: float, size: Size, heading: Heading, entity_id: str
) -> _Box:
    try:
        footprint = horizontal_footprint(*position, size, heading)
    except ValueError:
        raise _error(
            "The size and position for {entity} must form a box.", entity=entity_id
        ) from None
    height = size[1]
    top = bottom + height
    if not isfinite(top) or bottom >= top:
        raise _error("The size and position for {entity} must form a box.", entity=entity_id)
    return _Box(footprint, bottom, top)


def _check_slabs(
    floors: Sequence[Floor],
    floor_shapes: dict[str, Polygon],
    spaces_by_floor: dict[str, list[Space]],
    space_shapes: dict[str, Polygon],
) -> None:
    ordered = sorted(floors, key=lambda floor: floor.level)
    for lower, upper in pairwise(ordered):
        if upper.elevation_m < lower.elevation_m + lower.height_m - _GEOMETRY_TOLERANCE_M:
            raise _error("Floors must rise in level order without overlap.")

    for lower, upper in combinations(ordered, 2):
        slab_bottom = upper.elevation_m - upper.slab_depth_m
        if slab_bottom >= lower.elevation_m + lower.height_m - _GEOMETRY_TOLERANCE_M:
            continue
        slab = floor_shapes[upper.entity_id]
        for space in spaces_by_floor[lower.entity_id]:
            if slab.intersection(space_shapes[space.entity_id]).area > _GEOMETRY_TOLERANCE_AREA:
                raise _error(
                    "The slab for {floor} cuts into {space}.",
                    floor=upper.entity_id,
                    space=space.entity_id,
                )
        if (
            slab_bottom < lower.elevation_m - _GEOMETRY_TOLERANCE_M
            and slab.intersection(floor_shapes[lower.entity_id]).area > _GEOMETRY_TOLERANCE_AREA
        ):
            raise _error(
                "The slabs for {lower} and {upper} overlap.",
                lower=lower.entity_id,
                upper=upper.entity_id,
            )


def _touches_wall(volume: _Box, room: Polygon) -> bool:
    min_x, min_z, max_x, max_z = volume.footprint.bounds
    for (x_start, z_start), (x_end, z_end) in pairwise(room.exterior.coords):
        for wall_x in (min_x, max_x):
            if (
                _same_surface(x_start, wall_x)
                and _same_surface(x_end, wall_x)
                and _overlap(min_z, max_z, min(z_start, z_end), max(z_start, z_end))
                > _GEOMETRY_TOLERANCE_M
            ):
                return True
        for wall_z in (min_z, max_z):
            if (
                _same_surface(z_start, wall_z)
                and _same_surface(z_end, wall_z)
                and _overlap(min_x, max_x, min(x_start, x_end), max(x_start, x_end))
                > _GEOMETRY_TOLERANCE_M
            ):
                return True
    return False


def _check_doorway(
    item: PlacedObject,
    volume: _Box,
    spaces: dict[str, Space],
    space_shapes: dict[str, Polygon],
) -> None:
    if (
        not isinstance(item, MapObject)
        or item.kind not in DOOR_KINDS
        or len(item.connected_space_ids) != 1
    ):
        raise _error("The doorway for {entity} must join two named spaces.", entity=item.entity_id)
    connected_id = item.connected_space_ids[0]
    if spaces[connected_id].floor_id != spaces[item.space_id].floor_id:
        raise _error("The doorway for {entity} must stay on one floor.", entity=item.entity_id)
    x, z = item.position_xz_m
    min_x, min_z, max_x, max_z = volume.footprint.bounds
    if item.placement.heading_degrees in (90, 270):
        opening = LineString(((x, min_z), (x, max_z)))
    else:
        opening = LineString(((min_x, z), (max_x, z)))
    room, connected = space_shapes[item.space_id], space_shapes[connected_id]
    wall = room.boundary.intersection(connected.boundary)
    if (
        wall.length <= _GEOMETRY_TOLERANCE_M
        or not wall.buffer(_GEOMETRY_TOLERANCE_M).covers(opening)
        or not room.union(connected).buffer(_GEOMETRY_TOLERANCE_M).covers(volume.footprint)
        or volume.footprint.intersection(room).area <= _GEOMETRY_TOLERANCE_AREA
        or volume.footprint.intersection(connected).area <= _GEOMETRY_TOLERANCE_AREA
    ):
        raise _error(
            "The doorway for {entity} must cross the wall between the spaces.", entity=item.entity_id
        )


def _part_box(part: AdjustablePart) -> _Box:
    x, bottom, z = part.position_m
    return _centered_box((x, z), bottom, part.size_m, 0, part.entity_id)


def _check_air_handler(item: AirHandler) -> None:
    housing = _centered_box((0, 0), 0, item.placement.size_m, 0, item.entity_id)
    fan, coil = _part_box(item.fan), _part_box(item.cooling_coil)
    for part, volume in ((item.fan, fan), (item.cooling_coil, coil)):
        if not housing.holds_footprint(volume) or volume.top > housing.top + _GEOMETRY_TOLERANCE_M:
            raise _error(
                "The part {part} must fit inside {housing}.",
                part=part.entity_id,
                housing=item.entity_id,
            )
    if fan.intersects(coil):
        raise _error("The parts inside {entity} overlap.", entity=item.entity_id)


def _check_placement(
    item: PlacedObject,
    volume: _Box,
    floor: Floor,
    spaces: dict[str, Space],
    space_shapes: dict[str, Polygon],
    placed: dict[str, tuple[PlacedObject, _Box]],
) -> None:
    placement = item.placement
    if volume.top > floor.elevation_m + floor.height_m + _GEOMETRY_TOLERANCE_M:
        raise _error("The object {entity} must fit below the ceiling.", entity=item.entity_id)
    if placement.mount == "doorway":
        _check_doorway(item, volume, spaces, space_shapes)
        return

    room = space_shapes[item.space_id]
    if not room.buffer(_GEOMETRY_TOLERANCE_M).covers(volume.footprint):
        raise _error(
            "The footprint for {entity} must stay inside its space.", entity=item.entity_id
        )
    if (
        isinstance(item, MapObject)
        and item.kind in DOOR_KINDS
        and item.connected_space_ids
    ):
        raise _error("Mount the connected door {entity} in its doorway.", entity=item.entity_id)
    if placement.mount == "floor" and not _same_surface(placement.bottom_m, 0):
        raise _error("The object {entity} must touch the floor.", entity=item.entity_id)
    if placement.mount == "ceiling" and not _same_surface(
        volume.top, floor.elevation_m + floor.height_m
    ):
        raise _error("The object {entity} must touch the ceiling.", entity=item.entity_id)
    if placement.mount == "wall" and not _touches_wall(volume, room):
        raise _error("The object {entity} must touch a wall along an edge.", entity=item.entity_id)
    if placement.mount == MOUNT_UNDER_EQUIPMENT:
        support_id = placement.support_id
        support = placed.get(support_id) if support_id is not None else None
        if (
            support is None
            or not isinstance(support[0], (AirHandler, AirOutlet))
            or support[0].space_id != item.space_id
            or not support[1].holds_footprint(volume)
            or not _same_surface(volume.top, support[1].bottom)
        ):
            raise _error(
                "The object {entity} must fit against the underside of its equipment.",
                entity=item.entity_id,
            )


def check_geometry(
    floors: Sequence[Floor], spaces: Sequence[Space], objects: Iterable[PlacedObject]
) -> None:
    floor_by_id = {floor.entity_id: floor for floor in floors}
    space_by_id = {space.entity_id: space for space in spaces}
    floor_shapes = {
        floor.entity_id: _polygon(floor.outline_xz_m, floor.entity_id) for floor in floors
    }
    space_shapes: dict[str, Polygon] = {}
    spaces_by_floor: dict[str, list[Space]] = defaultdict(list)
    for space in spaces:
        outline = _polygon(space.outline_xz_m, space.entity_id)
        if not floor_shapes[space.floor_id].covers(outline):
            raise _error(
                "The outline for {entity} must stay inside its floor.", entity=space.entity_id
            )
        space_shapes[space.entity_id] = outline
        spaces_by_floor[space.floor_id].append(space)

    for floor_spaces in spaces_by_floor.values():
        for first_space, second_space in combinations(floor_spaces, 2):
            if (
                space_shapes[first_space.entity_id]
                .intersection(space_shapes[second_space.entity_id])
                .area
                > 0
            ):
                raise _error(
                    "The outlines for {first} and {second} overlap.",
                    first=first_space.entity_id,
                    second=second_space.entity_id,
                )
    _check_slabs(floors, floor_shapes, spaces_by_floor, space_shapes)

    placed = {
        item.entity_id: (
            item,
            _centered_box(
                item.position_xz_m,
                floor_by_id[space_by_id[item.space_id].floor_id].elevation_m
                + item.placement.bottom_m,
                item.placement.size_m,
                item.placement.heading_degrees,
                item.entity_id,
            ),
        )
        for item in objects
    }
    for item, volume in placed.values():
        floor = floor_by_id[space_by_id[item.space_id].floor_id]
        _check_placement(item, volume, floor, space_by_id, space_shapes, placed)
        if isinstance(item, AirHandler):
            _check_air_handler(item)

    for (first, first_box), (second, second_box) in combinations(placed.values(), 2):
        if first_box.intersects(second_box):
            raise _error(
                "The objects {first} and {second} overlap.",
                first=first.entity_id,
                second=second.entity_id,
            )
