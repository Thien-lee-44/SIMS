"""Native condition routing with real isolated persistence and queue; no provider."""
import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from test_calibrated_readings import context
from test_observation_incidents import batch, intake, state

from incident_platform.buildings.reports.demo_reports import building_incident_id
from incident_platform.buildings.reports.incident_context import IncidentBuildingContext
from incident_platform.buildings.reports.practice_intake import PracticeIntake
from incident_platform.buildings.reports.reading_map import ReadingMap, ReadingPath
from incident_platform.buildings.simulation.observations import now_utc
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue, _jobs
from incident_platform.persistence.building_observations import BuildingObservationStore, _tables
from incident_platform.persistence.schema import metadata
from incident_platform.persistence.state_store import PostgresStore


def test_incident_identity_is_stable_valid_and_run_scoped():
    first = "building_" + uuid4().hex
    second = "building_" + uuid4().hex
    assert building_incident_id(first) == first.replace("building_", "practice_", 1)
    assert building_incident_id(first, 2) == building_incident_id(first, 2)
    assert len({building_incident_id(r, n) for r in (first, second) for n in (1, 2, 3)}) == 6
    with pytest.raises(ValueError):
        building_incident_id(first, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_source", ["reduced_air_delivery", "first_sensor_bias"])
async def test_two_native_incidents_are_persisted_scoped_and_queued_once(first_source):
    schema = "incident_routing_check_" + uuid4().hex
    base = create_async_engine(os.environ["BUILDING_QUEUE_TEST_URL"])
    engine = base.execution_options(schema_translate_map={None: schema})
    try:
        async with base.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
            await connection.run_sync(_tables.create_all)
            await connection.run_sync(_jobs.create)
        store = PostgresStore(engine)
        readings = BuildingObservationStore(engine)
        queue = BuildingAnalysisQueue(engine)
        service, _, _, _ = intake()
        run = context().run.model_copy(update={"run_id": "building_" + uuid4().hex,
                                              "step_seconds": 5})
        service.run = run
        paths = tuple(ReadingPath(point=room+"_temperature", entity_id=room+"_sensor",
                                 room_id=room, equipment_ids=(), relation_ids=(room+"_link",))
                      for room in ("lower", "upper"))
        service.reading_map = ReadingMap(paths, frozenset(("lower", "upper")),
                                        frozenset(p.point for p in paths))
        service._intake = PracticeIntake(store, IncidentBuildingContext(run, service.reading_map)).ingest
        service._supporting_intake = PracticeIntake(store).ingest
        service._queue = queue
        await readings.start(run)
        service.detector.assessments = {"lower": state(first_source),
                                       "upper": state(incident="normal_for_observed_context")}
        async def deliver(second):
            observed = batch(second, "lower", "upper").model_copy(update={"received_at": now_utc().isoformat()})
            await readings.record(run, observed)
            await service.receive(observed, second+10)
        await deliver(0)
        first = await queue.claim()
        assert first is not None
        await queue.finish(first, {"status": "completed"})
        if first_source == "first_sensor_bias":
            service.detector.assessments["lower"] = state(incident="normal_for_observed_context") | {
                "sensor_watch": {"confirmed": True, "episodes": 2}}
        await deliver(10)
        if first_source == "first_sensor_bias":
            service.detector.assessments["lower"] = state(first_source) | {
                "sensor_watch": {"confirmed": True, "episodes": 3}}
            await deliver(15)
            assert await queue.claim() is None
        service.detector.assessments["upper"] = state("reduced_cooling_delivery")
        await deliver(20)
        second = await queue.claim()
        assert second is not None and second.incident_id != first.incident_id
        assert first.incident_id == building_incident_id(run.run_id)
        assert second.incident_id == building_incident_id(run.run_id, 2)
        await queue.finish(second, {"status": "completed"})
        await deliver(30)
        assert await queue.claim() is None
        for job, room, cutoff in ((first, "lower", 0), (second, "upper", 20)):
            saved = await store.evidence(job.incident_id, job.report_id)
            assert saved is not None and saved.record.entity_refs == (room+"_sensor",)
            checked = await queue.context(job.incident_id, job.report_id)
            assert checked.run.run_id == run.run_id
            assert checked.through_simulation_second == cutoff
            assert {p.room_id for p in checked.paths} == {room}
            assert not await queue.enqueue(job.incident_id, job.report_id, None)
        # A report selector from another incident must not acquire its context.
        with pytest.raises(ValueError, match="saved report context"):
            await queue.context(first.incident_id, second.report_id)
        original = await store.evidence(first.incident_id, first.report_id)
        assert original is not None
        update = original.record.model_copy(update={"evidence_id": "followup_reading",
            "received_at": now_utc().isoformat(),
            "raw_ref": f"simulation:{original.delivery.scenario_id}/{original.record.source_id}/followup_reading"})
        delivery = original.delivery.model_copy(update={"event_id": "deliver_followup_reading", "sequence": 2})
        public = PracticeIntake(store)
        assert (await public.ingest(update, delivery)).status == "accepted"
        assert (await public.ingest(update, delivery)).status == "duplicate"
        assert len((await store.current_state(first.incident_id, first.incident_id)).evidence_refs) == 2
        assert len((await store.current_state(second.incident_id, second.incident_id)).evidence_refs) == 1
        assert await queue.claim() is None
        invalid = delivery.model_copy(update={"run_id": first.incident_id+"_incident_2"})
        assert (await public.ingest(update, invalid)).status == "rejected"
    finally:
        async with base.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await base.dispose()
