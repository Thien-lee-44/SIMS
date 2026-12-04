"""Export the checked map, geometry scene and extra building links."""

from itertools import combinations
from math import isfinite
from typing import Final, Literal

from shapely.geometry import Polygon

from incident_platform.buildings.design.components import (
    ROOM,
    AirHandler,
    AirOutlet,
    DesignRecord,
    Positive,
    TemperatureSensor,
)
from incident_platform.buildings.design.scene import BuildingSource, build_scene
from incident_platform.buildings.design.spec import BuildingSpec, building_spec_hash
from incident_platform.common.content_hash import hash_json
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.digital_twin.map_model import (
    BUILDING_MAP_KIND,
    ENTITY_ROOM,
    ENTITY_SENSOR,
    RELATION_CONTAINS,
    RELATION_DEPENDS_ON,
    Entity,
    EntityKind,
    KnownAttribute,
    Relation,
    RelationKind,
    SourceCitation,
)
from incident_platform.digital_twin.query import get_map_identity

_MINIMUM_SHARED_WALL_M: Final = 0.1
_LOCATED_IN: Final = "located_in"
ADJACENT_TO: Final = "adjacent_to"
MONITORS: Final = "monitors"
PART_OF: Final = "part_of"
SERVES: Final = "serves"
BUILDING_MAP_FILE: Final = "building_map.json"
BUILDING_RELATIONS_FILE: Final = "building_relations.json"
type ExtraLinkKind = Literal["adjacent_to", "connects_space", "monitors", "part_of", "serves"]


class ExtraLink(DesignRecord):
    relation_id: StableId
    kind: ExtraLinkKind
    from_entity_id: StableId
    to_entity_id: StableId
    sources: tuple[SourceCitation, ...]


class BuildingRelations(BuildingSource):
    minimum_shared_wall_m: Positive
    relations: tuple[ExtraLink, ...]


def _link_id(kind: str, source: str, target: str) -> str:
    # Hash the pair so long IDs and separators in those IDs stay unambiguous.
    return f"{kind}:{hash_json([source, target])}"


def _entity(
    entity_id: str, kind: EntityKind, source: SourceCitation, **fields: str | float | bool
) -> Entity:
    return Entity(
        entity_id=entity_id, kind=kind, label=entity_id.replace("_", " "),
        attributes={key: KnownAttribute(status="known", value=value) for key, value in fields.items()},
        sources=(source,),
    )


def _relation(kind: RelationKind, source: str, target: str, citation: SourceCitation) -> Relation:
    return Relation(
        relation_id=_link_id(kind, source, target),
        kind=kind,
        from_entity_id=source,
        to_entity_id=target,
        sources=(citation,),
    )


def _extra_link(
    kind: ExtraLinkKind, source: str, target: str, *citations: SourceCitation
) -> ExtraLink:
    return ExtraLink(
        relation_id=_link_id(kind, source, target),
        kind=kind,
        from_entity_id=source,
        to_entity_id=target,
        sources=citations,
    )


def build_static_artifacts(
    spec: BuildingSpec, *, data_as_of: str, minimum_shared_wall_m: float = _MINIMUM_SHARED_WALL_M
) -> dict[str, bytes]:
    """Make all three files from one building design and its geometry."""
    if not isfinite(minimum_shared_wall_m) or minimum_shared_wall_m <= 0:
        raise ValueError("The minimum shared wall length must be a positive distance.")
    design_hash = building_spec_hash(spec)
    revision = str(spec.design_revision)

    def cite(pointer: str) -> SourceCitation:
        return SourceCitation(
            source_id=spec.building_id, source_revision=revision,
            record_ref=f"sha256:{design_hash}#{pointer}",
        )

    design = cite("")
    entities = [_entity(spec.building_id, "building", design)]
    relations: list[Relation] = []
    extra: list[ExtraLink] = []
    for index, floor in enumerate(spec.floors):
        source = cite(f"/floors/{index}")
        entities.append(_entity(
            floor.entity_id, "area", source,
            level=floor.level, height_m=floor.height_m, elevation_m=floor.elevation_m,
        ))
        relations.append(_relation(RELATION_CONTAINS, spec.building_id, floor.entity_id, source))

    space_sources: dict[str, SourceCitation] = {}
    shapes: dict[str, Polygon] = {}
    for index, space in enumerate(spec.spaces):
        source = cite(f"/spaces/{index}")
        space_sources[space.entity_id] = source
        shapes[space.entity_id] = Polygon(space.outline_xz_m)
        kind: EntityKind = ENTITY_ROOM if space.kind == ROOM else "area"
        entities.append(_entity(space.entity_id, kind, source))
        relations.append(_relation(RELATION_CONTAINS, space.floor_id, space.entity_id, source))

    for left, right in combinations(sorted(spec.spaces, key=lambda space: space.entity_id), 2):
        if left.floor_id != right.floor_id:
            continue
        left_wall = shapes[left.entity_id].boundary
        right_wall = shapes[right.entity_id].boundary
        if left_wall.intersection(right_wall).length >= minimum_shared_wall_m:
            extra.append(_extra_link(
                ADJACENT_TO, left.entity_id, right.entity_id,
                space_sources[left.entity_id], space_sources[right.entity_id],
            ))

    for index, map_object in enumerate(spec.objects):
        source = cite(f"/objects/{index}")
        entities.append(_entity(map_object.entity_id, "asset", source))
        relations.append(_relation(_LOCATED_IN, map_object.entity_id, map_object.space_id, source))
        for space_id in map_object.connected_space_ids:
            extra.append(_extra_link("connects_space", map_object.entity_id, space_id, source))

    for index, equipment in enumerate(spec.equipment):
        pointer = f"/equipment/{index}"
        source = cite(pointer)
        entities.append(_entity(
            equipment.entity_id, "device", source, rated_airflow_kg_s=equipment.rated_airflow_kg_s,
        ))
        relations.append(_relation(_LOCATED_IN, equipment.entity_id, equipment.space_id, source))
        if isinstance(equipment, AirOutlet):
            relations.append(_relation(
                RELATION_DEPENDS_ON, equipment.entity_id, equipment.air_handler_id, source,
            ))
            extra.append(_extra_link(SERVES, equipment.entity_id, equipment.served_room_id, source))
        if isinstance(equipment, AirHandler):
            for name, part in (("fan", equipment.fan), ("cooling_coil", equipment.cooling_coil)):
                part_source = cite(f"{pointer}/{name}")
                entities.append(_entity(part.entity_id, "device", part_source))
                extra.append(_extra_link(PART_OF, part.entity_id, equipment.entity_id, part_source))
                relations.append(_relation(_LOCATED_IN, part.entity_id, equipment.space_id, source))

    for index, sensor in enumerate(spec.sensors):
        source = cite(f"/sensors/{index}")
        entities.append(_entity(sensor.entity_id, ENTITY_SENSOR, source))
        relations.append(_relation(_LOCATED_IN, sensor.entity_id, sensor.space_id, source))
        target = sensor.room_id if isinstance(sensor, TemperatureSensor) else sensor.outlet_id
        extra.append(_extra_link(MONITORS, sensor.entity_id, target, source))

    building_map = parse_dt_map({
        "schema_id": BUILDING_MAP_KIND,
        "map_id": spec.building_id,
        "map_revision": revision,
        "data_as_of": data_as_of,
        "sources": (design,),
        "entities": entities,
        "relations": relations,
    })
    map_source = BuildingSource(
        building_id=spec.building_id,
        design_revision=spec.design_revision,
        building_hash=design_hash,
        map_ref=get_map_identity(building_map),
    )
    scene = build_scene(spec, map_source)
    extended = BuildingRelations(
        building_id=map_source.building_id,
        design_revision=map_source.design_revision,
        building_hash=map_source.building_hash,
        map_ref=map_source.map_ref,
        minimum_shared_wall_m=minimum_shared_wall_m,
        relations=tuple(extra),
    )
    return {
        BUILDING_MAP_FILE: dt_map_hash_bytes(building_map),
        "building_scene.json": write_model_json(scene),
        BUILDING_RELATIONS_FILE: write_model_json(extended),
    }
