"""Synthetic routing tests: no simulator, provider, scenario labels or future samples."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from incident_platform.buildings.reports.observation_intake import ObservationIntake
from incident_platform.buildings.simulation.demo_run import DemoRun, DemoRunView
from incident_platform.buildings.simulation.observations import (
    ObservationBatch,
    PointReading,
    ReadingKind,
)


def batch(second, *rooms):
    return ObservationBatch(simulation_second=second, received_at=f"2026-12-01T01:00:{second:02d}Z",
        readings=tuple(PointReading(point=room+"_temperature", entity_id=room+"_sensor",
            kind=ReadingKind.TEMPERATURE, value=300.0, unit="K") for room in rooms))


def intake():
    service = object.__new__(ObservationIntake)
    service.run = SimpleNamespace(run_id="building_0123456789abcdef0123456789abcdef")
    service._branches = {"lower":"lower_handler", "upper":"upper_handler"}
    service.reading_map = SimpleNamespace(paths=tuple(SimpleNamespace(point=room+"_temperature", room_id=room)
                                                    for room in ("lower", "upper")))
    service._active, service._incident_count = {}, 0
    service.detector = SimpleNamespace(assessments={}, source_result=lambda context: None)
    delivered, queued, inspected = [], [], []
    async def ingest(record, delivery):
        delivered.append((record, delivery))
        return SimpleNamespace(status="accepted")
    async def enqueue(incident, report, assessment):
        queued.append((incident, report))
    service._intake = service._supporting_intake = ingest
    service._queue = SimpleNamespace(context=AsyncMock(return_value=None), enqueue=enqueue)
    service._save_report = lambda *args: None
    service.supporting_records = lambda observed, selected: ()
    def inspect(observed):
        inspected.append(observed.simulation_second)
        return tuple(r for r in observed.readings if service.detector.assessments[r.entity_id.removesuffix("_sensor")]["incident"] == "incident")
    service.inspect = inspect
    return service, delivered, queued, inspected


def state(source=None, incident="incident"):
    return {"source_class":source, "incident":incident}


@pytest.mark.asyncio
async def test_later_independent_condition_dispatches_after_first_job_finished_without_spam():
    service, delivered, queued, inspected = intake()
    service.detector.assessments = {"lower":state("reduced_air_delivery"), "upper":state(incident="normal_for_observed_context")}
    await service.receive(batch(0,"lower","upper"),10)
    assert len(queued)==1
    # A worker finishing the first incident does not gate future observation.
    await service.receive(batch(10,"lower","upper"),20)
    service.detector.assessments["upper"] = state("reduced_cooling_delivery")
    await service.receive(batch(20,"lower","upper"),30)
    await service.receive(batch(30,"lower","upper"),40)
    assert inspected == [0,10,20,30]
    assert len(queued)==2 and queued[0][0] != queued[1][0]
    assert [record.entity_refs for record,_ in delivered] == [("lower_sensor",),("upper_sensor",)]
    assert [delivery.run_id for _,delivery in delivered] == [item[0] for item in queued]
    assert delivered[1][0].observed_at == batch(20,"upper").received_at


@pytest.mark.asyncio
async def test_sensor_condition_recovery_and_recurrence_are_distinct_from_room_heating():
    service, _, queued, inspected = intake()
    service.detector.assessments = {"lower":state("first_sensor_bias")}
    await service.receive(batch(0,"lower"),10)
    await service.receive(batch(10,"lower"),20)
    assert len(queued)==1 and ("lower","sensor_comparison") in service._active
    service.detector.assessments["lower"] = state(incident="missing_evidence")
    await service.receive(batch(20,"lower"),30)
    assert ("lower","sensor_comparison") in service._active
    service.detector.assessments["lower"] = state(incident="normal_for_observed_context")
    await service.receive(batch(30,"lower"),40)
    assert not service._active
    service.detector.assessments["lower"] = state("first_sensor_bias")
    await service.receive(batch(40,"lower"),50)
    assert len(queued)==2 and queued[0][0] != queued[1][0]
    assert all(family!="thermal" for _,family in service._active)
    assert inspected == [0,10,20,30,40]


@pytest.mark.asyncio
async def test_normal_and_missing_evidence_never_enqueue():
    service, delivered, queued, inspected = intake()
    for second,status in [(0,"normal_for_observed_context"),(10,"missing_evidence"),(20,"not_identified")]:
        service.detector.assessments={"lower":state(incident=status)}
        await service.receive(batch(second,"lower"),second+10)
    assert inspected==[0,10,20] and not delivered and not queued


def test_current_report_list_does_not_mix_incident_scopes():
    from incident_platform.buildings.reports.demo_reports import DemoReportView
    runner=DemoRun(None,None)
    runner._view=DemoRunView(run_id="building_routing_check")
    for incident,report_id in [("incident_a","first"),("incident_b","second")]:
        report=DemoReportView(id=report_id,entity_id="sensor",source="sensor",origin="simulation",
            simulation_second=0,observed_at="2026-12-01T01:00:00Z",received_at="2026-12-01T01:00:00Z")
        runner._save_report(incident,report)
    assert runner.view.incident_ids==("incident_a","incident_b")
    assert runner.view.incident_id=="incident_b"
    assert [r.id for r in runner.view.reports]==["second"]


@pytest.mark.asyncio
async def test_refining_unknown_source_does_not_create_a_second_incident():
    service, _, queued, _ = intake()
    service.detector.assessments={"lower":state()}
    await service.receive(batch(0,"lower"),10)
    service.detector.assessments={"lower":state("reduced_air_delivery")}
    await service.receive(batch(10,"lower"),20)
    service.detector.assessments={"lower":state()}
    await service.receive(batch(20,"lower"),30)
    assert len(queued)==1


@pytest.mark.asyncio
@pytest.mark.parametrize("gap_second", [10, 25, 40])
async def test_confirmed_recurring_watch_keeps_one_incident_across_normal_gaps(gap_second):
    service, _, queued, _ = intake()
    watch = {"confirmed": True, "episodes": 2}
    service.detector.assessments = {"lower": state("first_sensor_bias") | {"sensor_watch": watch}}
    await service.receive(batch(0, "lower"), 5)
    incident = queued[0][0]
    service.detector.assessments["lower"] = state(incident="normal_for_observed_context") | {"sensor_watch": watch}
    await service.receive(batch(gap_second, "lower"), gap_second + 5)
    assert ("lower", "sensor_comparison") in service._active
    service.detector.assessments["lower"] = state("first_sensor_bias") | {
        "sensor_watch": {"confirmed": True, "episodes": 3}}
    await service.receive(batch(gap_second + 5, "lower"), gap_second + 10)
    assert len(queued) == 1 and queued[0][0] == incident
