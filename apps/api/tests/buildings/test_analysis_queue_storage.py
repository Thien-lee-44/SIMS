"""Exercise the queue migration and concurrent claims in an isolated PostgreSQL schema."""
import asyncio
import importlib.util
import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from test_calibrated_readings import context

from incident_platform.buildings.analysis.source_readings import SourceAssessmentResult
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue
from incident_platform.persistence.building_observations import _contexts


@pytest.mark.asyncio
async def test_queue_migration_keeps_one_request_and_exact_context():
    url=os.environ["BUILDING_QUEUE_TEST_URL"]
    schema="analysis_queue_check_"+uuid4().hex
    base=create_async_engine(url)
    engine=base.execution_options(schema_translate_map={None:schema})
    migration=Path(__file__).parents[2]/"alembic/versions/queue_building_analysis.py"
    spec=importlib.util.spec_from_file_location("queue_migration",migration)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        async with base.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.run_sync(lambda c:_contexts.create(c))
        async with base.begin() as connection:
            await connection.execute(text(f'SET LOCAL search_path TO "{schema}"'))
            def upgrade(c):
                with Operations.context(MigrationContext.configure(c)):
                    module.upgrade()
            await connection.run_sync(upgrade)
        queue=BuildingAnalysisQueue(engine)
        building=context()
        assessment=SourceAssessmentResult(source=None,reading_order=(),reads=0,
            rooms_to_watch=(),recovered_reads=(),outside_model=False)
        async with engine.begin() as connection:
            await connection.execute(_contexts.insert().values(run_id="incident",evidence_id="report",
                building_run_id=building.run.run_id,document=building.model_dump(mode="json")))
        assert sorted(await asyncio.gather(queue.enqueue("incident","report",assessment),
                                           queue.enqueue("incident","report",assessment)))==[False,True]
        requests=await asyncio.gather(queue.claim(),queue.claim())
        assert sum(item is not None for item in requests)==1
        job=next(item for item in requests if item is not None)
        assert await queue.assessment(building)==assessment
        changed=building.model_copy(update={"through_simulation_second":building.through_simulation_second+10})
        with pytest.raises(ValueError,match="another report context"):
            await queue.assessment(changed)
        await queue.finish(job,{"model_calls":0,"status":"completed"})
        assert (await queue.status(building.run.run_id))["status"]=="completed"
        assert not await queue.enqueue("incident","report",assessment)
        assert await queue.claim() is None
        with pytest.raises(ValueError,match="saved report context"):
            await queue.enqueue("incident","missing",assessment)
    finally:
        async with base.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await base.dispose()
