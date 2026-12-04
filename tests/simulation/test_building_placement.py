"""Check the occupied volumes of building objects and the surfaces they touch."""

import pytest
from incident_platform.buildings.design.components import (
    AdjustablePart,
    AirHandler,
    Floor,
    Heading,
    MapObject,
    Mount,
    Placement,
    Point,
    Size,
    Space,
)
from incident_platform.buildings.design.geometry import check_geometry, horizontal_footprint
from pydantic_core import PydanticCustomError


def _floor(entity_id: str = "office_floor", *, level: int = 1, elevation: float = 0) -> Floor:
    return Floor(
        entity_id=entity_id,
        level=level,
        elevation_m=elevation,
        height_m=3,
        slab_depth_m=0.2,
        outline_xz_m=((0, 0), (8, 0), (8, 4), (0, 4)),
    )


def _room(
    entity_id: str = "office",
    *,
    min_x: float = 0,
    max_x: float = 4,
    floor_id: str = "office_floor",
) -> Space:
    return Space(
        entity_id=entity_id,
        kind="room",
        floor_id=floor_id,
        outline_xz_m=((min_x, 0), (max_x, 0), (max_x, 4), (min_x, 4)),
    )


def _object(
    entity_id: str,
    position: Point,
    *,
    space_id: str = "office",
    size: Size = (1, 1, 1),
    bottom: float = 0,
    heading: Heading = 0,
    mount: Mount = "floor",
    support_id: str | None = None,
) -> MapObject:
    return MapObject(
        kind="desk",
        entity_id=entity_id,
        space_id=space_id,
        position_xz_m=position,
        placement=Placement(
            size_m=size,
            bottom_m=bottom,
            heading_degrees=heading,
            mount=mount,
            support_id=support_id,
        ),
    )


def test_face_and_wall_contact_are_allowed() -> None:
    wall_object = _object("wall_unit", (0.125, 2), size=(0.25, 1, 1), bottom=1, mount="wall")
    ceiling_object = _object(
        "ceiling_unit", (0.125, 2), size=(0.25, 1, 1), bottom=2, mount="ceiling"
    )
    left_desk = _object("left_desk", (1.5, 2))
    right_desk = _object("right_desk", (2.5, 2))
    check_geometry((_floor(),), (_room(),), (wall_object, ceiling_object, left_desk, right_desk))


def test_a_turned_rectangle_swaps_width_and_depth() -> None:
    shape = horizontal_footprint(2, 3, (1, 0.5, 2), 90)
    assert shape.bounds == (1, 2.5, 3, 3.5)
    rotated = _object("turned_desk", (0.6, 2), size=(1, 1, 2), heading=90)
    with pytest.raises(PydanticCustomError, match="footprint.*stay inside"):
        check_geometry((_floor(),), (_room(),), (rotated,))


def test_intersection_requires_overlap_on_all_three_axes() -> None:
    first = _object("first_desk", (1.5, 2))
    second = _object("second_desk", (2.49, 2))
    with pytest.raises(PydanticCustomError, match="first_desk and second_desk overlap"):
        check_geometry((_floor(),), (_room(),), (first, second))


@pytest.mark.parametrize(
    ("mount", "bottom", "message"),
    [
        ("floor", 0.1, "touch the floor"),
        ("ceiling", 1.9, "touch the ceiling"),
        ("wall", 1, "touch a wall"),
    ],
)
def test_mounts_require_contact_with_the_named_surface(
    mount: Mount, bottom: float, message: str
) -> None:
    item = _object("room_unit", (2, 2), bottom=bottom, mount=mount)
    with pytest.raises(PydanticCustomError, match=message):
        check_geometry((_floor(),), (_room(),), (item,))


def test_wall_contact_must_be_along_an_edge_of_the_actual_outline() -> None:
    room = Space(
        entity_id="office",
        kind="room",
        floor_id="office_floor",
        outline_xz_m=((0, 2), (2, 0), (4, 2), (2, 4)),
    )
    # The corners touch the diagonal walls only at points.
    wall_unit = _object("wall_unit", (2, 2), size=(2, 1, 2), bottom=1, mount="wall")
    with pytest.raises(PydanticCustomError, match="wall along an edge"):
        check_geometry((_floor(),), (room,), (wall_unit,))


def _door(position: Point = (4, 2), heading: Heading = 90) -> MapObject:
    return MapObject(
        kind="door",
        entity_id="office_door",
        space_id="office",
        connected_space_ids=("next_room",),
        position_xz_m=position,
        placement=Placement(
            size_m=(1.2, 2, 0.1), bottom_m=0, heading_degrees=heading, mount="doorway"
        ),
    )


def test_a_door_can_cross_the_named_shared_wall() -> None:
    check_geometry((_floor(),), (_room(), _room("next_room", min_x=4, max_x=8)), (_door(),))


@pytest.mark.parametrize(
    ("position", "heading"),
    [((3.9, 2), 90), ((4, 2), 0), ((4, 0.2), 90)],
)
def test_a_door_must_follow_the_shared_wall_for_its_width(
    position: Point, heading: Heading
) -> None:
    with pytest.raises(PydanticCustomError, match="must cross the wall between the spaces"):
        check_geometry(
            (_floor(),),
            (_room(), _room("next_room", min_x=4, max_x=8)),
            (_door(position, heading),),
        )


def test_a_door_cannot_overlap_furniture_on_either_side_of_its_wall() -> None:
    desk = _object("desk_by_door", (4.2, 2), space_id="next_room", size=(0.4, 1, 0.4))
    with pytest.raises(PydanticCustomError, match="office_door and desk_by_door overlap"):
        check_geometry(
            (_floor(),), (_room(), _room("next_room", min_x=4, max_x=8)), (_door(), desk)
        )


def test_upper_slab_can_touch_the_ceiling_but_cannot_cut_into_the_room() -> None:
    lower = _floor()
    upper_room = _room("upstairs_office", floor_id="upper_floor")
    check_geometry(
        (lower, _floor("upper_floor", level=2, elevation=3.2)), (_room(), upper_room), ()
    )
    with pytest.raises(PydanticCustomError, match="upper_floor cuts into office"):
        check_geometry(
            (lower, _floor("upper_floor", level=2, elevation=3.1)), (_room(), upper_room), ()
        )


def _handler(*, coil_position: tuple[float, float, float] = (0.3, 0.1, 0)) -> AirHandler:
    return AirHandler(
        kind="air_handler",
        entity_id="office_air_handler",
        space_id="office",
        position_xz_m=(2, 2),
        placement=Placement(
            size_m=(1.2, 0.5, 0.6), bottom_m=2.5, heading_degrees=0, mount="ceiling"
        ),
        rated_airflow_kg_s=0.5,
        supply_temperature_k=289,
        fan=AdjustablePart(
            entity_id="supply_fan",
            lowest_health=0.1,
            position_m=(-0.3, 0.1, 0),
            size_m=(0.3, 0.2, 0.3),
        ),
        cooling_coil=AdjustablePart(
            entity_id="cooling_coil",
            lowest_health=0.1,
            position_m=coil_position,
            size_m=(0.3, 0.2, 0.3),
        ),
    )


def test_part_can_touch_equipment_underside() -> None:
    sensor = _object(
        "underside_unit",
        (2, 2),
        size=(0.2, 0.2, 0.2),
        bottom=2.3,
        mount="under_equipment",
        support_id="office_air_handler",
    )
    check_geometry((_floor(),), (_room(),), (sensor, _handler()))


@pytest.mark.parametrize(
    ("position", "bottom", "support"),
    [
        ((2, 2), 2.2, "office_air_handler"),
        ((2.6, 2), 2.3, "office_air_handler"),
        ((2, 2), 2.3, "missing_equipment"),
    ],
)
def test_part_must_touch_and_fit_its_named_equipment(
    position: Point, bottom: float, support: str
) -> None:
    sensor = _object(
        "underside_unit",
        position,
        size=(0.2, 0.2, 0.2),
        bottom=bottom,
        mount="under_equipment",
        support_id=support,
    )
    with pytest.raises(PydanticCustomError, match="underside of its equipment"):
        check_geometry((_floor(),), (_room(),), (sensor, _handler()))


@pytest.mark.parametrize(
    ("position", "message"),
    [
        ((-0.3, 0.1, 0), "parts inside office_air_handler overlap"),
        ((0.8, 0.1, 0), "cooling_coil must fit inside"),
        ((0.3, 0.4, 0), "cooling_coil must fit inside"),
    ],
)
def test_internal_parts_must_fit_and_have_separate_volumes(
    position: tuple[float, float, float], message: str
) -> None:
    with pytest.raises(PydanticCustomError, match=message):
        check_geometry((_floor(),), (_room(),), (_handler(coil_position=position),))
