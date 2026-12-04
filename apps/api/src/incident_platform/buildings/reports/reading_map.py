"""Find which rooms and equipment a simulator point describes."""

from collections import defaultdict
from pathlib import Path

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingSource
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.buildings.design.static_map import (
    BUILDING_MAP_FILE,
    BUILDING_RELATIONS_FILE,
    MONITORS,
    PART_OF,
    SERVES,
    BuildingRelations,
    build_static_artifacts,
)
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    FAN_HEALTH,
    TEMPERATURE,
    SignalMap,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.map_model import ENTITY_ROOM, RELATION_DEPENDS_ON
from incident_platform.digital_twin.query import get_map_identity


class ReadingPath(DesignRecord):
    point: StableId
    entity_id: StableId
    room_id: StableId
    equipment_ids: tuple[StableId, ...]
    relation_ids: tuple[StableId, ...]


class ReportReadingPaths(DesignRecord):
    paths: tuple[ReadingPath, ...]
    equipment_outside_rooms: tuple[StableId, ...] = ()


class ReadingMap:
    def __init__(
        self, paths: tuple[ReadingPath, ...], room_ids: frozenset[str],
        measured_points: frozenset[str],
    ) -> None:
        self.paths = paths
        self.room_ids = room_ids
        self.measured_points = measured_points

    def for_analysis_report(self, refs: tuple[str, ...]) -> ReportReadingPaths:
        """Include physical points in reported rooms and their shared supply branch."""
        direct = self.for_report(refs)
        rooms = {path.room_id for path in direct.paths}
        supply = {equipment for path in self.paths
                  if path.room_id in rooms and path.point in self.measured_points
                  for equipment in path.equipment_ids}
        rooms.update(path.room_id for path in self.paths
                     if path.point in self.measured_points and supply.intersection(path.equipment_ids))
        return ReportReadingPaths(
            paths=tuple(path for path in self.paths
                        if path.room_id in rooms and path.point in self.measured_points),
            equipment_outside_rooms=direct.equipment_outside_rooms,
        )

    def for_report(self, refs: tuple[str, ...]) -> ReportReadingPaths:
        targets = set(refs)
        rooms = targets & self.room_ids
        equipment = targets.intersection(item for path in self.paths for item in path.equipment_ids)
        if rooms:
            room_paths = tuple(path for path in self.paths if path.room_id in rooms)
            matches = equipment.intersection(item for path in room_paths for item in path.equipment_ids)
            return ReportReadingPaths(
                paths=tuple(path for path in room_paths if not equipment or not path.equipment_ids
                            or matches.intersection(path.equipment_ids)),
                equipment_outside_rooms=tuple(sorted(equipment - matches)),
            )
        picked = tuple(
            path for path in self.paths
            if path.entity_id in targets or targets.intersection(path.equipment_ids)
        )
        served_rooms = {path.room_id for path in picked if targets.intersection(path.equipment_ids)}
        return ReportReadingPaths(paths=tuple(path for path in self.paths if path in picked or (
            not path.equipment_ids and path.room_id in served_rooms
        )))


def load_reading_map(
    folder: Path, design: BuildingSpec, expected: BuildingSource, signals: SignalMap,
) -> ReadingMap:
    graph = load_dt_map_json((folder / BUILDING_MAP_FILE).read_bytes())
    links = BuildingRelations.model_validate(strict_json_loads((folder / BUILDING_RELATIONS_FILE).read_bytes()))
    generated = build_static_artifacts(design, data_as_of=graph.data_as_of,
                                       minimum_shared_wall_m=links.minimum_shared_wall_m)
    if (get_map_identity(graph) != expected.map_ref
        or get_map_identity(load_dt_map_json(generated[BUILDING_MAP_FILE])) != expected.map_ref
        or links != BuildingRelations.model_validate(strict_json_loads(generated[BUILDING_RELATIONS_FILE]))):
        raise ValueError("The building map and links must match the checked design and scene.")
    rooms = frozenset(entity.entity_id for entity in graph.entities if entity.kind == ENTITY_ROOM)
    monitors = {link.from_entity_id: link for link in links.relations if link.kind == MONITORS}
    serves = {link.from_entity_id: link for link in links.relations if link.kind == SERVES}
    parts = {link.from_entity_id: link for link in links.relations if link.kind == PART_OF}
    dependencies = {link.from_entity_id: link for link in graph.relations if link.kind == RELATION_DEPENDS_ON}
    outlets_by_handler: dict[str, list[str]] = defaultdict(list)
    for outlet in serves:
        outlets_by_handler[dependencies[outlet].to_entity_id].append(outlet)
    fans_by_handler: dict[str, list[str]] = defaultdict(list)
    for control in signals.inputs:
        if control.quantity == FAN_HEALTH and control.entity_id in parts:
            fans_by_handler[parts[control.entity_id].to_entity_id].append(control.entity_id)

    def outlet_path(point: str, entity: str, outlet: str, first_link: str) -> ReadingPath:
        served, supply = serves[outlet], dependencies[outlet]
        handler = supply.to_entity_id
        fans = fans_by_handler[handler]
        relation_ids = (first_link, served.relation_id, supply.relation_id, *(parts[fan].relation_id for fan in fans))
        return ReadingPath(
            point=point, entity_id=entity, room_id=served.to_entity_id,
            equipment_ids=(outlet, handler, *fans),
            relation_ids=tuple(dict.fromkeys(relation_ids)),
        )

    paths = []
    for item in signals.measurements:
        link = monitors.get(item.entity_id)
        if item.quantity == TEMPERATURE and link is not None and link.to_entity_id in rooms:
            paths.append(ReadingPath(
                point=item.point, entity_id=item.entity_id, room_id=link.to_entity_id,
                equipment_ids=(), relation_ids=(link.relation_id,),
            ))
        elif item.quantity == AIRFLOW and link is not None and link.to_entity_id in serves:
            paths.append(outlet_path(item.point, item.entity_id, link.to_entity_id, link.relation_id))
        else:
            raise ValueError("Each selected measurement must match a room or outlet in the building map.")
    for control in signals.inputs:
        if control.quantity == FAN_HEALTH and control.entity_id in parts:
            part = parts[control.entity_id]
            for outlet in outlets_by_handler[part.to_entity_id]:
                for point in (control.point, control.activation_point):
                    paths.append(outlet_path(point, control.entity_id, outlet, part.relation_id))
    return ReadingMap(tuple(paths), rooms, frozenset(
        item.point for item in signals.measurements if item.quantity in (TEMPERATURE, AIRFLOW)
    ))
