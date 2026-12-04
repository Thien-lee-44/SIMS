"""Uncalibrated compartment illustration; never a fire-safety prediction.

Volumes below control the drawing, not sensor concentrations, hazard limits or
BOPTEST telemetry. Smoke rises to a ceiling layer and transfers only through
explicitly opened access links from the checked building design.
"""

from dataclasses import dataclass, field
from typing import Final

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.contracts.fields import StableId, reject_duplicates

RISE_METRES_PER_SECOND: Final = 1.0
ILLUSTRATED_VOLUME_PER_SECOND: Final = 1.5
OPENING_TRANSFER_PER_SECOND: Final = 0.6
MAX_LAYER_FRACTION: Final = 0.8
MAX_EXERCISE_SECONDS: Final = 600
MAX_ADVANCE_SECONDS: Final = 10


class VerticalSmokeRoute(DesignRecord):
    opening_id: StableId
    lower_space_id: StableId
    upper_space_id: StableId


class SmokeAirflow(DesignRecord):
    opening_id: StableId
    from_space_id: StableId
    to_space_id: StableId


@dataclass(frozen=True)
class Compartment:
    id: str
    floor_id: str
    area: float
    height: float
    elevation: float


@dataclass(frozen=True)
class Opening:
    id: str
    first: str
    second: str
    top: float
    vertical: bool


def _area(points: tuple[tuple[float, float], ...]) -> float:
    return abs(sum(x * points[(i + 1) % len(points)][1]
                   - points[(i + 1) % len(points)][0] * z
                   for i, (x, z) in enumerate(points))) / 2


@dataclass
class SmokeIllustration:
    rooms: dict[str, Compartment]
    openings: tuple[Opening, ...]
    origin: str
    opened: frozenset[str]
    airflow: tuple[SmokeAirflow, ...] = ()
    second: int = 0
    volume: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_design(
        cls, design: BuildingSpec, origin: str, opened: frozenset[str],
        vertical_routes: tuple[VerticalSmokeRoute, ...] = (),
        airflow: tuple[SmokeAirflow, ...] = (),
    ) -> "SmokeIllustration":
        floors = {item.entity_id: item for item in design.floors}
        rooms = {item.entity_id: Compartment(
            item.entity_id, item.floor_id, _area(item.outline_xz_m),
            floors[item.floor_id].height_m, floors[item.floor_id].elevation_m,
        ) for item in design.spaces}
        if origin not in rooms or next(item for item in design.spaces if item.entity_id == origin).kind != "room":
            raise ValueError("Choose a registered room for the illustrated fire.")
        openings = tuple(Opening(item.entity_id, item.space_id, other,
                                 item.placement.bottom_m + item.placement.size_m[1],
                                 rooms[item.space_id].floor_id != rooms[other].floor_id)
                         for item in design.objects
                         if item.kind in ("door", "emergency_exit", "stairs")
                         for other in item.connected_space_ids)
        spaces = {item.entity_id: item for item in design.spaces}
        objects = {item.entity_id: item for item in design.objects}
        reject_duplicates(tuple(route.opening_id for route in vertical_routes))
        for route in vertical_routes:
            access = objects.get(route.opening_id)
            lower, upper = rooms.get(route.lower_space_id), rooms.get(route.upper_space_id)
            if (access is None or access.kind != "stairs" or lower is None or upper is None
                or lower.floor_id == upper.floor_id or lower.elevation >= upper.elevation
                or access.space_id not in (lower.id, upper.id)
                or spaces[lower.id].kind != "stairwell" or spaces[upper.id].kind != "stairwell"
                or any(link.id == route.opening_id for link in openings)):
                raise ValueError("Register a stair opening between its named lower and upper spaces.")
            openings += (Opening(route.opening_id, lower.id, upper.id, lower.height, True),)
        reject_duplicates(tuple(flow.opening_id for flow in airflow))
        for flow in airflow:
            if not any(link.id == flow.opening_id and link.vertical
                       and {link.first, link.second} == {flow.from_space_id, flow.to_space_id}
                       for link in openings) or flow.opening_id not in opened:
                raise ValueError("Simulated airflow must follow an opened registered vertical link.")
        if not opened <= {item.id for item in openings}:
            raise ValueError("Only registered access links can be opened.")
        return cls(rooms, openings, origin, opened, airflow=airflow, volume=dict.fromkeys(rooms, 0.0))

    def advance(self, target: int) -> None:
        if not self.second <= target <= min(MAX_EXERCISE_SECONDS, self.second + MAX_ADVANCE_SECONDS):
            raise ValueError("Advance by at most ten simulation seconds.")
        while self.second < target:
            self.second += 1
            source = self.rooms[self.origin]
            if self.second >= source.height / RISE_METRES_PER_SECOND:
                self.volume[self.origin] += ILLUSTRATED_VOLUME_PER_SECOND
            # Arriving smoke waits for the next step before crossing another opening.
            available = self.volume.copy()
            changes = dict.fromkeys(self.rooms, 0.0)
            for link in self.openings:
                if link.id not in self.opened:
                    continue
                first, second = self.rooms[link.first], self.rooms[link.second]
                depth_a = self.volume[first.id] / first.area
                depth_b = self.volume[second.id] / second.area
                if link.vertical:
                    lower, upper = (first, second) if first.elevation < second.elevation else (second, first)
                    # A downward path needs an explicit simulated airflow, never gravity.
                    flow = next((item for item in self.airflow if item.opening_id == link.id), None)
                    source, destination = ((self.rooms[flow.from_space_id], self.rooms[flow.to_space_id])
                                      if flow is not None else (lower, upper))
                    capacity = max(0.0, destination.area * destination.height * MAX_LAYER_FRACTION
                                   - self.volume[destination.id] - changes[destination.id])
                    transfer = min(available[source.id], OPENING_TRANSFER_PER_SECOND, capacity)
                    available[source.id] -= transfer
                    changes[source.id] -= transfer
                    changes[destination.id] += transfer
                else:
                    high, low = (first, second) if depth_a >= depth_b else (second, first)
                    depth = max(depth_a, depth_b)
                    spill = max(0.0, depth - max(0.0, high.height - link.top))
                    equalizing_volume = abs(depth_a - depth_b) / (1 / high.area + 1 / low.area)
                    transfer = min(available[high.id], spill * OPENING_TRANSFER_PER_SECOND, equalizing_volume)
                    available[high.id] -= transfer
                    changes[high.id] -= transfer
                    changes[low.id] += transfer
            for room in self.rooms.values():
                self.volume[room.id] = min(self.volume[room.id] + changes[room.id],
                                           room.area * room.height * MAX_LAYER_FRACTION)

    def layers(self) -> list[dict[str, str | float]]:
        return [{"room_id": item.id, "floor_id": item.floor_id,
                 "depth_m": self.volume[item.id] / item.area,
                 "ceiling_m": item.elevation + item.height}
                for item in self.rooms.values() if self.volume[item.id] > 0]
