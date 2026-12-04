"""Smoke intake -> durable incident -> normal queue, with no provider worker."""
import os
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from test_calibrated_readings import context

from incident_platform.buildings.reports.smoke_observation_intake import (
    SmokeObservation,
    SmokeObservationIntake,
)
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue, _jobs
from incident_platform.persistence.building_observations import _contexts, _runs
from incident_platform.persistence.schema import metadata
from incident_platform.persistence.state_store import PostgresStore


@pytest.mark.asyncio
async def test_real_storage_keeps_safety_alert_before_one_normal_job(tmp_path):
    schema = "smoke_intake_check_" + uuid4().hex
    base = create_async_engine(os.environ["BUILDING_QUEUE_TEST_URL"])
    engine = base.execution_options(schema_translate_map={None: schema})
    try:
        async with base.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
            for table in (_runs, _contexts, _jobs):
                await connection.run_sync(table.create)
        store = PostgresStore(engine)
        queue = BuildingAnalysisQueue(engine)
        run = context().run
        incident = "practice_" + uuid4().hex
        intake = SmokeObservationIntake(store=store, queue=queue, run=run, incident_id=incident,
                                        floors={"room": "floor"}, folder=tmp_path / "new_run")
        await intake.start()
        assert intake.folder.is_dir()
        assert intake.folder.stat().st_mode & 0o077 == 0
        observation = SmokeObservation(room_id="room", source_id="illustrated_indicator", active=False,
                                       observed_at="2026-11-30T09:00:00Z", simulation_second=10)
        assert await intake.receive(observation) is None
        assert await store.current_state(incident, incident) is None
        assert await queue.claim() is None
        from incident_platform.buildings.simulation.zone_tracer import TracerSample
        sample = TracerSample(point_id="co_point_room", room_id="room", value=0.4,
                              observed_at=observation.observed_at)
        observation = observation.model_copy(update={"active": True, "co_samples": (sample,)})
        view = await intake.receive(observation)
        assert view is not None
        state = await store.current_state(incident, incident)
        assert state is not None and len(state.evidence_refs) == 1
        assert (await queue.status(run.run_id))["status"] == "queued"
        checked = await queue.context(incident, view.id)
        assert not checked.latest and not checked.history
        assert checked.indicators[0].value is True
        assert checked.indicators[0].room_id == "room"
        from incident_platform.buildings.reports.saved_reports import saved_report_view
        accepted = (await store.evidence_many(incident, (view.id,)))[0]
        assert accepted.record.payload["co_samples"][0]["value"] == 0.4
        card = saved_report_view(accepted.record, checked)
        assert card.source == "sensor" and card.entity_id == "room"
        assert "origin_room_id" not in checked.model_dump_json()
        await intake.receive(observation.model_copy(update={"active": True}))
        job = await queue.claim()
        assert job is not None and job.requires_source_assessment is False
        assert job.source_assessment is None
        assert await queue.claim() is None
    finally:
        async with base.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await base.dispose()
