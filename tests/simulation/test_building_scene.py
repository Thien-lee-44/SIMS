"""Check that exported scene objects and links match a checked building design."""

import json
from collections.abc import Iterable
from pathlib import Path

import pytest
from incident_platform.buildings.design.scene import BuildingScene, PlacedShape, SpaceVolume
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.buildings.design.static_map import (
    BuildingRelations,
    ExtraLink,
    build_static_artifacts,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.map_check_codes import DT_PERMISSION_DENIED
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import Entity, Relation
from incident_platform.digital_twin.query import (
    GraphQueryError,
    get_map_identity,
    select_graph,
)
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    ResolvedLocation,
)

REPOSITORY = Path(__file__).resolve().parents[2]
DESIGN_PATH = REPOSITORY / "simulation/one_room/building.json"
DESIGN_TIME = "2026-11-25T09:00:00Z"


@pytest.mark.parametrize(
    "design_folder",
    ["ho_chi_minh_city_public_office", "da_nang_training_centre", "office_building"],
)
def test_web_map_matches_the_current_building_design(design_folder: str) -> None:
    design = REPOSITORY / "simulation" / design_folder / "building.json"
    spec = load_building_spec(design.read_bytes())
    scene = REPOSITORY / "apps/web/public/buildings" / f"{spec.building_id}.json"
    exported = build_static_artifacts(spec, data_as_of="2026-11-28T00:00:00Z")
    assert scene.read_bytes() == exported["building_scene.json"]


def test_files_record_the_same_design_and_the_exact_checked_map() -> None:
    spec = load_building_spec(DESIGN_PATH.read_bytes())
    artifacts = build_static_artifacts(spec, data_as_of=DESIGN_TIME)
    assert artifacts == build_static_artifacts(spec, data_as_of="2026-11-25T16:00:00+07:00")
    assert artifacts != build_static_artifacts(spec, data_as_of="2026-11-25T09:01:00Z")
    saved_map = load_dt_map_json(artifacts["building_map.json"])
    scene = BuildingScene.model_validate_json(artifacts["building_scene.json"])
    extended = BuildingRelations.model_validate_json(artifacts["building_relations.json"])
    assert scene.building_hash == extended.building_hash == building_spec_hash(spec)
    assert saved_map.map_id == scene.building_id == extended.building_id == spec.building_id
    assert scene.design_revision == extended.design_revision == spec.design_revision
    assert str(spec.design_revision) == saved_map.map_revision
    assert scene.map_ref == extended.map_ref == get_map_identity(saved_map)
    assert scene.map_ref.value == hash_bytes(artifacts["building_map.json"])

    entities = {item.entity_id for item in saved_map.entities}
    assert {item.entity_id for item in scene.objects} == entities - {saved_map.map_id}
    assert all(
        {link.from_entity_id, link.to_entity_id} <= entities for link in extended.relations
    )
    cited: tuple[Entity | Relation | ExtraLink, ...] = (
        *saved_map.entities, *saved_map.relations, *extended.relations,
    )
    all_sources = (
        *saved_map.sources,
        *(source for item in cited for source in item.sources),
    )
    for source in all_sources:
        assert source.source_id == spec.building_id
        assert source.source_revision == saved_map.map_revision
        address, pointer = source.record_ref.split("#")
        assert address == f"sha256:{scene.building_hash}"
        contents = json.loads(write_model_json(spec))
        for section in pointer.split("/")[1:]:
            contents = contents[int(section)] if isinstance(contents, list) else contents[section]
        assert contents is not None


def test_room_and_equipment_use_the_dimensions_in_the_design() -> None:
    spec = load_building_spec(DESIGN_PATH.read_bytes())
    artifacts = build_static_artifacts(spec, data_as_of=DESIGN_TIME)
    scene = BuildingScene.model_validate_json(artifacts["building_scene.json"])
    objects = {item.entity_id: item for item in scene.objects}
    room = objects["meeting_room"].shape
    assert isinstance(room, SpaceVolume)
    assert room.outline_xz_m == spec.spaces[0].outline_xz_m
    assert room.floor_height_m == spec.floors[0].height_m
    assert room.elevation_m == spec.floors[0].elevation_m
    air_handler = objects["room_air_handler"].shape
    fan = objects["supply_fan"].shape
    assert isinstance(air_handler, PlacedShape)
    assert isinstance(fan, PlacedShape)
    assert air_handler.position_m == (1, 0, 2)
    assert fan.position_m == (1 - 0.44, 0.26, 2)
    assert air_handler.air_handler_id is None
    assert fan.air_handler_id == "room_air_handler"
    assert air_handler.size_m == (1.8, 1.32, 1)
    assert fan.mount == "inside_housing"


def test_walls_must_share_length_and_access_links_follow_the_door_design() -> None:
    data = json.loads(DESIGN_PATH.read_bytes())
    data["floors"][0]["outline_xz_m"] = [[0, 0], [12, 0], [12, 10], [0, 10]]
    data["spaces"] += [
        {
            "entity_id": "main_corridor",
            "kind": "corridor",
            "floor_id": "office_floor",
            "outline_xz_m": [[0, 6], [8, 6], [8, 8], [0, 8]],
        },
        {
            "entity_id": "north_stairwell",
            "kind": "stairwell",
            "floor_id": "office_floor",
            "outline_xz_m": [[8, 8], [10, 8], [10, 10], [8, 10]],
        },
    ]
    data["objects"] = [
        {
            "entity_id": "meeting_room_door", "kind": "door", "space_id": "meeting_room",
            "connected_space_ids": ["main_corridor"], "position_xz_m": [4, 6],
            "placement": {
                "size_m": [0.9, 2.12, 0.08], "bottom_m": 0,
                "heading_degrees": 0, "mount": "doorway",
            },
        }
    ]
    spec = load_building_spec(json.dumps(data).encode())
    artifacts = build_static_artifacts(spec, data_as_of=DESIGN_TIME)
    extended = BuildingRelations.model_validate_json(artifacts["building_relations.json"])
    links = {
        (item.kind, item.from_entity_id, item.to_entity_id) for item in extended.relations
    }
    assert links == {
        ("adjacent_to", "main_corridor", "meeting_room"),
        ("connects_space", "meeting_room_door", "main_corridor"),
        ("monitors", "room_air_temperature", "meeting_room"),
        ("monitors", "outlet_airflow", "meeting_room_outlet"),
        ("part_of", "supply_fan", "room_air_handler"),
        ("part_of", "cooling_coil", "room_air_handler"),
        ("serves", "meeting_room_outlet", "meeting_room"),
    }
    longer_wall = build_static_artifacts(spec, data_as_of=DESIGN_TIME, minimum_shared_wall_m=9)
    extended = BuildingRelations.model_validate_json(longer_wall["building_relations.json"])
    assert extended.minimum_shared_wall_m == 9
    assert all(link.kind != "adjacent_to" for link in extended.relations)
    with pytest.raises(ValueError, match="positive distance"):
        build_static_artifacts(spec, data_as_of=DESIGN_TIME, minimum_shared_wall_m=0)


class _TestScope:
    def __init__(self, entity_ids: Iterable[str], relation_ids: Iterable[str]) -> None:
        self.entity_ids = tuple(entity_ids)
        self.relation_ids = tuple(relation_ids)

    def scope_for(self, query: GraphQuery) -> GraphScope:
        return GraphScope(
            allowed_query=query,
            permitted_entity_ids=self.entity_ids,
            permitted_relation_ids=self.relation_ids,
            permitted_relation_types=query.relation_types,
            permitted_attribute_ids=(),
            scope_complete=True,
        )


def test_location_uses_the_existing_query_and_permission_checks() -> None:
    spec = load_building_spec(DESIGN_PATH.read_bytes())
    artifacts = build_static_artifacts(spec, data_as_of=DESIGN_TIME)
    saved_map = load_dt_map_json(artifacts["building_map.json"])
    query = GraphQuery.model_validate({
        "query_id": "locate_supply_fan",
        "map_ref": get_map_identity(saved_map),
        "kind": "location",
        "target_entity_id": "supply_fan",
        "relation_types": ["contains", "located_in"],
        "selected_attribute_ids": [],
        "max_depth": 5,
        "max_nodes": 10,
        "as_of": DESIGN_TIME,
        "map_age_limit": {"policy_id": "check_design_age", "max_age_ms": 0},
    })
    provider = _TestScope(
        (item.entity_id for item in saved_map.entities),
        (link.relation_id for link in saved_map.relations),
    )
    result = select_graph(saved_map, query, scope_provider=provider)
    assert isinstance(result.location, ResolvedLocation)
    assert result.location.entity_id == "meeting_room"
    assert {item.entity_id for item in result.entities} == {
        "test_building", "office_floor", "meeting_room", "supply_fan",
    }
    with pytest.raises(GraphQueryError) as denied:
        select_graph(saved_map, query, scope_provider=_TestScope(("meeting_room",), ()))
    assert denied.value.violations[0].code == DT_PERMISSION_DENIED
