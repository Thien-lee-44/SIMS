"""Check spatial queries using the generated room and explicit test permissions."""

import json
from collections.abc import Iterable
from math import hypot
from pathlib import Path

import pytest
from incident_platform.buildings.design.scene import BuildingScene, BuildingSource
from incident_platform.buildings.design.spatial_queries import (
    BuildingLinkMatch,
    BuildingLinksQuery,
    BuildingQuery,
    BuildingQueryError,
    BuildingQueryStatus,
    BuildingReadScope,
    NearbyMatch,
    NearbyQuery,
    search_building,
)
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.design.static_map import (
    BuildingRelations,
    ExtraLinkKind,
    build_static_artifacts,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.map_check_codes import (
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    UNTRUSTED_DT_PERMISSION,
)

_DESIGN_PATH = Path(__file__).resolve().parents[2] / "simulation/one_room/building.json"
_SAVED_AT = "2026-11-25T09:00:00Z"
_MAP_FILE = "building_map.json"
_SCENE_FILE = "building_scene.json"
_LINKS_FILE = "building_relations.json"
_OUTLET_DISTANCE = hypot(7.92 - 4.5, 3.91 - 2.4)
_FLOW_SENSOR_DISTANCE = hypot(7.92 - 4.13, 3.91 - 2.1)


class _GeneratedFiles:
    def __init__(self, artifacts: dict[str, bytes]) -> None:
        self.artifacts = artifacts
        self.reads: list[str] = []
        scene = BuildingScene.model_validate_json(artifacts[_SCENE_FILE])
        self.ref = BuildingSource(
            building_id=scene.building_id,
            design_revision=scene.design_revision,
            building_hash=scene.building_hash,
            map_ref=scene.map_ref,
        )

    def _read(self, name: str) -> bytes:
        self.reads.append(name)
        return self.artifacts[name]

    def read_map(self, source: BuildingSource, /) -> bytes:
        return self._read(_MAP_FILE)

    def read_scene(self, source: BuildingSource, /) -> bytes:
        return self._read(_SCENE_FILE)

    def read_relations(self, source: BuildingSource, /) -> bytes:
        return self._read(_LINKS_FILE)


@pytest.fixture
def one_room() -> _GeneratedFiles:
    spec = load_building_spec(_DESIGN_PATH.read_bytes())
    return _GeneratedFiles(build_static_artifacts(spec, data_as_of=_SAVED_AT))


def _scope(
    query: BuildingQuery,
    files: _GeneratedFiles,
    entity_ids: Iterable[str],
    *,
    geometry_ids: Iterable[str] = (),
    link_ids: Iterable[str] = (),
    complete: bool,
) -> BuildingReadScope:
    document = _SCENE_FILE if isinstance(query, NearbyQuery) else _LINKS_FILE
    return BuildingReadScope(
        allowed_query=query,
        permitted_entity_ids=frozenset(entity_ids),
        permitted_geometry_ids=frozenset(geometry_ids),
        permitted_link_ids=frozenset(link_ids),
        extension_hash=hash_bytes(files.artifacts[document]),
        scope_complete=complete,
    )


def test_real_objects_use_distance_between_their_footprints(one_room: _GeneratedFiles) -> None:
    query = NearbyQuery(source=one_room.ref, target_entity_id="room_air_temperature", radius_m=4.3)
    entities = ("meeting_room", "room_air_temperature", "meeting_room_outlet", "outlet_airflow")
    scope = _scope(query, one_room, entities, geometry_ids=entities, complete=True)

    result = search_building(query, authorize=lambda _: scope, sources=one_room)

    assert result.source == one_room.ref
    assert result.data_as_of == "2026-11-25T09:00:00.000000Z"
    assert result.status == BuildingQueryStatus.MATCHES_CHECKED
    nearby = [match for match in result.matches if isinstance(match, NearbyMatch)]
    assert len(result.matches) == len(nearby) == 3
    assert [match.entity_id for match in nearby] == [
        "meeting_room", "meeting_room_outlet", "outlet_airflow",
    ]
    assert [match.distance_m for match in nearby] == pytest.approx([
        0.0, _OUTLET_DISTANCE, _FLOW_SENSOR_DISTANCE,
    ])
    assert one_room.reads == [_MAP_FILE, _SCENE_FILE]


@pytest.mark.parametrize("target", ["room_air_temperature", "unlisted_sensor"])
def test_denied_targets_never_read_source_files(one_room: _GeneratedFiles, target: str) -> None:
    query = NearbyQuery(source=one_room.ref, target_entity_id=target, radius_m=5)
    scope = _scope(query, one_room, (), complete=False)

    with pytest.raises(BuildingQueryError) as caught:
        search_building(query, authorize=lambda _: scope, sources=one_room)

    assert caught.value.code == DT_PERMISSION_DENIED
    assert one_room.reads == []


def test_policy_must_allow_the_exact_query(one_room: _GeneratedFiles) -> None:
    original = NearbyQuery(source=one_room.ref, target_entity_id="meeting_room_outlet", radius_m=2)
    request = original.model_copy(update={"radius_m": 20})
    scope = _scope(original, one_room, ("meeting_room_outlet",), complete=True)

    for authorize in (lambda _: None, lambda _: scope):
        with pytest.raises(BuildingQueryError) as caught:
            search_building(request, authorize=authorize, sources=one_room)
        assert caught.value.code == UNTRUSTED_DT_PERMISSION
    assert one_room.reads == []


def test_permitted_target_still_needs_geometry_access(one_room: _GeneratedFiles) -> None:
    query = NearbyQuery(source=one_room.ref, target_entity_id="meeting_room_outlet", radius_m=3)
    scope = _scope(query, one_room, ("meeting_room_outlet",), complete=False)
    with pytest.raises(BuildingQueryError) as caught:
        search_building(query, authorize=lambda _: scope, sources=one_room)
    assert caught.value.code == DT_PERMISSION_DENIED
    assert one_room.reads == []


def test_partial_scope_reports_only_allowed_distances(one_room: _GeneratedFiles) -> None:
    query = NearbyQuery(source=one_room.ref, target_entity_id="meeting_room_outlet", radius_m=5)
    entities = ("meeting_room_outlet", "room_air_temperature", "supply_fan")
    geometry = ("meeting_room_outlet", "room_air_temperature", "outlet_airflow")
    scope = _scope(query, one_room, entities, geometry_ids=geometry, complete=False)

    result = search_building(query, authorize=lambda _: scope, sources=one_room)

    assert result.status == BuildingQueryStatus.INCOMPLETE
    (match,) = result.matches
    assert isinstance(match, NearbyMatch)
    assert match.entity_id == "room_air_temperature"
    assert match.distance_m == pytest.approx(_OUTLET_DISTANCE)


@pytest.mark.parametrize("name", ["building_hash", "design_revision", "map_ref"])
def test_map_must_link_to_the_requested_design(one_room: _GeneratedFiles, name: str) -> None:
    wrong_values = {
        "building_hash": "f" * 64,
        "design_revision": one_room.ref.design_revision + 1,
        "map_ref": one_room.ref.map_ref.model_copy(update={"value": "f" * 64}),
    }
    source = one_room.ref.model_copy(update={name: wrong_values[name]})
    query = NearbyQuery(source=source, target_entity_id="meeting_room_outlet", radius_m=5)
    scope = _scope(
        query,
        one_room,
        ("meeting_room_outlet",),
        geometry_ids=("meeting_room_outlet",),
        complete=True,
    )

    with pytest.raises(BuildingQueryError) as caught:
        search_building(query, authorize=lambda _: scope, sources=one_room)

    assert caught.value.code == DT_IDENTITY_MISMATCH
    assert one_room.reads == [_MAP_FILE]


@pytest.mark.parametrize("changed_field", ["geometry", "building_hash"])
def test_extension_bytes_and_source_must_both_match(
    one_room: _GeneratedFiles, changed_field: str
) -> None:
    query = NearbyQuery(source=one_room.ref, target_entity_id="meeting_room_outlet", radius_m=5)
    entities = ("meeting_room_outlet", "room_air_temperature")
    scope = _scope(query, one_room, entities, geometry_ids=entities, complete=True)
    scene = json.loads(one_room.artifacts[_SCENE_FILE])
    if changed_field == "geometry":
        sensor = next(
            item for item in scene["objects"] if item["entity_id"] == "room_air_temperature"
        )
        sensor["shape"]["position_m"] = [4, 0, 2]
    else:
        scene[changed_field] = "f" * 64
    one_room.artifacts[_SCENE_FILE] = json.dumps(scene).encode()
    if changed_field == "building_hash":
        scope = _scope(query, one_room, entities, geometry_ids=entities, complete=True)

    with pytest.raises(BuildingQueryError) as caught:
        search_building(query, authorize=lambda _: scope, sources=one_room)

    assert caught.value.code == DT_IDENTITY_MISMATCH
    assert one_room.reads == [_MAP_FILE, _SCENE_FILE]


def test_adjacency_needs_a_shared_wall_and_distance_stays_on_one_floor() -> None:
    data = json.loads(_DESIGN_PATH.read_bytes())
    lower_outline = [[0, 0], [12, 0], [12, 10], [0, 10]]
    data["floors"][0]["outline_xz_m"] = lower_outline
    data["floors"].append(
        {
            "entity_id": "upper_floor",
            "level": 2,
            "elevation_m": 3.3,
            "height_m": 3,
            "slab_depth_m": 0.2,
            "outline_xz_m": lower_outline,
        }
    )
    data["spaces"] += [
        {
            "entity_id": "main_corridor",
            "kind": "corridor",
            "floor_id": "office_floor",
            "outline_xz_m": [[0, 6], [8, 6], [8, 8], [0, 8]],
        },
        {
            "entity_id": "corner_space",
            "kind": "stairwell",
            "floor_id": "office_floor",
            "outline_xz_m": [[8, 6], [12, 6], [12, 10], [8, 10]],
        },
        {
            "entity_id": "upstairs_room",
            "kind": "room",
            "floor_id": "upper_floor",
            "outline_xz_m": [[0, 0], [8, 0], [8, 6], [0, 6]],
        },
    ]
    spec = load_building_spec(json.dumps(data).encode())
    files = _GeneratedFiles(build_static_artifacts(spec, data_as_of=_SAVED_AT))
    links = BuildingRelations.model_validate_json(files.artifacts[_LINKS_FILE])
    entities = ("meeting_room", "main_corridor", "corner_space", "upstairs_room")
    adjacent = BuildingLinksQuery(
        source=files.ref,
        target_entity_id="meeting_room",
        link_kind="adjacent_to",
    )
    scope = _scope(
        adjacent,
        files,
        entities,
        link_ids=(item.relation_id for item in links.relations),
        complete=True,
    )

    matches = search_building(adjacent, authorize=lambda _: scope, sources=files)
    assert tuple(match.entity_id for match in matches.matches) == ("main_corridor",)

    near = NearbyQuery(source=files.ref, target_entity_id="meeting_room", radius_m=1)
    near_scope = _scope(near, files, entities, geometry_ids=entities, complete=True)
    neighbors = search_building(near, authorize=lambda _: near_scope, sources=files)
    assert neighbors.matches == (NearbyMatch("corner_space", 0), NearbyMatch("main_corridor", 0))


@pytest.mark.parametrize(
    ("link_kind", "target", "other", "incoming"),
    [
        ("serves", "meeting_room_outlet", "meeting_room", False),
        ("monitors", "room_air_temperature", "meeting_room", False),
        ("part_of", "room_air_handler", "supply_fan", True),
    ],
)
def test_link_search_requires_permission_for_the_exact_link_and_both_ends(
    one_room: _GeneratedFiles, link_kind: ExtraLinkKind, target: str, other: str, incoming: bool
) -> None:
    links = BuildingRelations.model_validate_json(one_room.artifacts[_LINKS_FILE])
    link = next(
        item
        for item in links.relations
        if item.kind == link_kind and {target, other} == {item.from_entity_id, item.to_entity_id}
    )
    query = BuildingLinksQuery(
        source=one_room.ref,
        target_entity_id=target,
        link_kind=link_kind,
        incoming=incoming,
    )
    entities = (target, other, "cooling_coil")

    allowed = _scope(query, one_room, entities, link_ids=(link.relation_id,), complete=False)
    matches = search_building(query, authorize=lambda _: allowed, sources=one_room)
    assert matches.status == BuildingQueryStatus.INCOMPLETE
    assert matches.matches == (BuildingLinkMatch(other, link.relation_id),)

    denied_link = _scope(query, one_room, entities, complete=False)
    assert search_building(query, authorize=lambda _: denied_link, sources=one_room).matches == ()
    denied_other = _scope(query, one_room, (target,), link_ids=(link.relation_id,), complete=False)
    assert search_building(query, authorize=lambda _: denied_other, sources=one_room).matches == ()
