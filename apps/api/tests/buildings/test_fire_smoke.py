"""Check smoke topology, timing and independent evidence entry paths."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.simulation.demo_catalog import DemoCatalogFile, SelectedDemo
from incident_platform.buildings.simulation.fire_exercise import FireChoice, FireExercise
from incident_platform.buildings.simulation.fire_smoke import SmokeAirflow, SmokeIllustration
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.scenario.scheduler import SubmissionResult

ROOT = Path(__file__).resolve().parents[4]
BUILDINGS = ("da_nang_training_centre", "ho_chi_minh_city_public_office")


class TestIndicators:
    __test__ = False
    def __init__(self, intake, records):
        self.incident_id = "practice_" + uuid4().hex
        self.temporary = TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.intake, self.records = intake, records
        self.saved = {}
    async def receive(self, observation):
        from incident_platform.buildings.reports.demo_reports import DemoReportView
        from incident_platform.evidence.model import EvidenceWithSource
        from incident_platform.ingestion.service import EvidenceDelivery
        if not observation.active: return None
        if observation.room_id not in self.saved:
            key = "fire_sensor_" + observation.room_id
            record = EvidenceWithSource.model_validate({
                "schema_id":"evidence_with_source","evidence_id":key,"source_id":observation.source_id,
                "modality":"sensor","entity_refs":[observation.room_id],"observed_at":observation.observed_at,
                "received_at":observation.observed_at,"payload":{"illustration":True,
                    "simulation_second":observation.simulation_second},"raw_ref":"simulation:test/source/"+key,
                "processing_steps":[{"operation":"read_fire_illustration","producer":"test"}],"parent_evidence_ids":[]})
            delivery = EvidenceDelivery.model_validate({"run_id":self.incident_id,
                "scenario_id":"fire_smoke_illustration","scenario_input_id":"practice_reports",
                "event_id":"deliver_"+key,"sequence":len(self.records)+1})
            self.saved[observation.room_id] = record, delivery
        record,delivery=self.saved[observation.room_id]
        if not hasattr(self, "confirmed"): self.confirmed=set()
        if observation.room_id not in self.confirmed:
            await self.intake(record,delivery)
            self.confirmed.add(observation.room_id)
        record,delivery=self.saved[observation.room_id]
        return DemoReportView(id=record.evidence_id,entity_id=observation.room_id,source="sensor",
            origin="simulation",simulation_second=record.payload["simulation_second"],observed_at=record.observed_at,
            received_at=record.received_at,text="Illustrated signal")


def start_exercise(choice, room, intake, records):
    return FireExercise(choice, FireChoice(building_id=choice.design.building_id, room_id=room), uuid4(),
        intake, TestIndicators(intake,records), generator=SimpleNamespace(random=lambda:0.0))


def design(name):
    return load_building_spec((ROOT / "simulation" / name / "building.json").read_bytes())


@pytest.mark.parametrize("name", BUILDINGS)
def test_smoke_rises_then_stays_in_closed_compartment(name):
    spec = design(name)
    room = next(item for item in spec.spaces if item.kind == "room")
    model = SmokeIllustration.from_design(spec, room.entity_id, frozenset())
    model.advance(1)
    assert model.layers() == []
    for second in range(10, 301, 10):
        model.advance(second)
    assert {layer["room_id"] for layer in model.layers()} == {room.entity_id}
    before = model.layers()
    model.advance(300)
    assert model.layers() == before
    with pytest.raises(ValueError):
        model.advance(299)


@pytest.mark.parametrize("name", BUILDINGS)
def test_spread_requires_declared_open_access_not_adjacency_or_floor_overlap(name):
    spec = design(name)
    door = next(item for item in spec.objects if item.kind == "door" and item.connected_space_ids
                and next(room for room in spec.spaces if room.entity_id == item.space_id).kind == "room")
    model = SmokeIllustration.from_design(spec, door.space_id, frozenset({door.entity_id}))
    for second in range(10, 601, 10):
        model.advance(second)
    affected = {layer["room_id"] for layer in model.layers()}
    assert affected == {door.space_id, *door.connected_space_ids}
    assert all(layer["depth_m"] <= model.rooms[str(layer["room_id"])].height * .8 for layer in model.layers())
    with pytest.raises(ValueError):
        SmokeIllustration.from_design(spec, door.space_id, frozenset({"unregistered_link"}))


@pytest.mark.asyncio
@pytest.mark.parametrize("person_first", [False, True])
async def test_independent_first_reports_same_incident_and_duplicate_delivery(person_first):
    spec = design(BUILDINGS[0])
    room = next(item for item in spec.spaces if item.kind == "room").entity_id
    records = []
    async def intake(record, delivery):
        records.append((record, delivery))
        return SubmissionResult("accepted", {})
    choice = cast(SelectedDemo, SimpleNamespace(design=spec, scene=SimpleNamespace(
        building_id=spec.building_id, building_hash="checked_design")))
    exercise = start_exercise(choice, room, intake, records)
    key = uuid4()
    if person_first:
        await exercise.report(room, "I see smoke in this room.", key)
    await exercise.advance(10)
    if not person_first:
        await exercise.report(room, "I see smoke in this room.", key)
    await exercise.report(room, "I see smoke in this room.", key)
    await exercise.advance(10)
    assert len(records) == 2
    assert records[0][0].modality == ("field_report" if person_first else "sensor")
    assert records[0][0].payload["simulation_second"] == (0 if person_first else 6)
    assert {delivery.run_id for _, delivery in records} == {exercise.run_id}
    assert [delivery.sequence for _, delivery in records] == [1, 2]
    assert all(record.entity_refs == (room,) for record, _ in records)
    assert all(record.payload["illustration"] is True for record, _ in records)


@pytest.mark.asyncio
async def test_lost_storage_reply_retries_same_evidence_without_advancing_clock():
    spec = design(BUILDINGS[0])
    room = next(item for item in spec.spaces if item.kind == "room").entity_id
    records = []
    async def intake(record, delivery):
        records.append((record, delivery))
        if len(records) == 1:
            raise OSError("reply lost")
        return SubmissionResult("duplicate", {})
    choice = cast(SelectedDemo, SimpleNamespace(design=spec, scene=SimpleNamespace(
        building_id=spec.building_id, building_hash="checked_design")))
    exercise = start_exercise(choice, room, intake, records)
    key = uuid4()
    with pytest.raises(OSError):
        await exercise.report(room, "Smoke observation.", key)
    await exercise.report(room, "Smoke observation.", key)
    assert records[0] == records[1]
    assert len(exercise.reports) == 1
    assert exercise.model.second == 0


@pytest.mark.asyncio
async def test_sensor_retry_keeps_original_detection_time():
    spec = design(BUILDINGS[0])
    room = next(item for item in spec.spaces if item.kind == "room").entity_id
    records = []
    async def intake(record, delivery):
        records.append((record, delivery))
        if len(records) == 1:
            raise OSError("reply lost")
        return SubmissionResult("duplicate", {})
    choice = cast(SelectedDemo, SimpleNamespace(design=spec, scene=SimpleNamespace(
        building_id=spec.building_id, building_hash="checked_design")))
    exercise = start_exercise(choice, room, intake, records)
    with pytest.raises(OSError):
        await exercise.advance(10)
    stopped = exercise.model.second
    await exercise.advance(10)
    assert records[0] == records[1]
    assert records[0][0].payload["simulation_second"] == stopped
    assert exercise.model.second == 10
    assert len(exercise.reports) == 1


def test_explicit_stair_link_carries_smoke_upward_only():
    from incident_platform.buildings.simulation.fire_smoke import Compartment, Opening
    rooms = {"lower": Compartment("lower", "low_floor", 20, 3, 0),
             "upper": Compartment("upper", "high_floor", 20, 3, 3),
             "roof": Compartment("roof", "roof_floor", 20, 3, 6)}
    link = Opening("stairs", "lower", "upper", 3, True)
    rising = SmokeIllustration(rooms, (link,), "lower", frozenset({"stairs"}),
                              volume={"lower": 4.0, "upper": 0.0, "roof": 0.0})
    rising.advance(1)
    assert rising.volume["upper"] > 0
    upper = SmokeIllustration(rooms, (link,), "upper", frozenset({"stairs"}),
                             volume={"lower": 0.0, "upper": 4.0, "roof": 0.0})
    upper.advance(1)
    assert upper.volume["lower"] == 0
    assert rising.volume["roof"] == upper.volume["roof"] == 0


def test_open_door_does_not_move_equal_layers_or_overshoot_equilibrium():
    from incident_platform.buildings.simulation.fire_smoke import Compartment, Opening
    rooms = {"left": Compartment("left", "floor", 20, 3, 0),
             "right": Compartment("right", "floor", 40, 3, 0)}
    link = Opening("door", "left", "right", 3, False)
    model = SmokeIllustration(rooms, (link,), "left", frozenset({"door"}),
                             volume={"left": 2.0, "right": 4.0})
    model.advance(1)
    assert model.volume == {"left": 2.0, "right": 4.0}


@pytest.mark.parametrize("name", BUILDINGS)
@pytest.mark.parametrize("downward", [False, True])
@pytest.mark.parametrize("closed", [False, True])
def test_registered_vertical_route_and_closed_control(name, downward, closed):
    spec = design(name)
    catalog = DemoCatalogFile.model_validate(strict_json_loads((ROOT / "simulation/building_catalog.json").read_bytes()))
    profile = next(item for item in catalog.profiles if item.id == name)
    route = profile.smoke_routes[0]
    source = route.upper_space_id if downward else route.lower_space_id
    destination = route.lower_space_id if downward else route.upper_space_id
    stair_door = next(item for item in spec.objects if item.kind == "door"
                      and item.space_id == source and item.connected_space_ids)
    hall = stair_door.connected_space_ids[0]
    door = next(item for item in spec.objects if item.kind == "door"
                and hall in item.connected_space_ids
                and next(room for room in spec.spaces if room.entity_id == item.space_id).kind == "room")
    opened = {door.entity_id, stair_door.entity_id}
    if not closed:
        opened.add(route.opening_id)
    flow = (SmokeAirflow(opening_id=route.opening_id,
                        from_space_id=source, to_space_id=destination),) if downward and not closed else ()
    model = SmokeIllustration.from_design(spec, door.space_id, frozenset(opened), profile.smoke_routes, flow)
    first = {}
    for second in range(1, 601):
        model.advance(second)
        for layer in model.layers():
            first.setdefault(layer["room_id"], second)
    assert first[door.space_id] >= model.rooms[door.space_id].height
    assert first[source] > first[hall] > first[door.space_id]
    if closed:
        assert destination not in first
    else:
        assert first[destination] > first[source]
    assert set(first) == {door.space_id, hall, source} | (set() if closed else {destination})


def test_downward_flow_rejects_closed_unregistered_or_wrong_endpoints():
    spec = design(BUILDINGS[0])
    catalog = DemoCatalogFile.model_validate(strict_json_loads((ROOT / "simulation/building_catalog.json").read_bytes()))
    profile = next(item for item in catalog.profiles if item.id == spec.building_id)
    route = profile.smoke_routes[0]
    origin = next(room.entity_id for room in spec.spaces if room.kind == "room")
    flow = SmokeAirflow(opening_id=route.opening_id,
                       from_space_id=route.upper_space_id, to_space_id=route.lower_space_id)
    for opened, flows, routes in [
        (frozenset(), (flow,), profile.smoke_routes),
        (frozenset({route.opening_id}), (flow,), ()),
        (frozenset({route.opening_id}), (flow.model_copy(update={"to_space_id": origin}),), profile.smoke_routes),
        (frozenset({route.opening_id}), (flow, flow), profile.smoke_routes),
    ]:
        with pytest.raises(ValueError):
            SmokeIllustration.from_design(spec, origin, opened, routes, flows)


def test_registered_route_rejects_wrong_floor_or_non_stair_object():
    spec = design(BUILDINGS[0])
    catalog = DemoCatalogFile.model_validate(strict_json_loads((ROOT / "simulation/building_catalog.json").read_bytes()))
    profile = next(item for item in catalog.profiles if item.id == spec.building_id)
    route = profile.smoke_routes[0]
    origin = next(room.entity_id for room in spec.spaces if room.kind == "room")
    for changed in [
        route.model_copy(update={"upper_space_id": route.lower_space_id}),
        route.model_copy(update={"opening_id": "training_room_door"}),
        route.model_copy(update={"upper_space_id": origin}),
    ]:
        with pytest.raises(ValueError):
            SmokeIllustration.from_design(spec, origin, frozenset(), (changed,))
