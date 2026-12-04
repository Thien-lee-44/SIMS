"""Synthetic unit records; no provider or simulator calls."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from test_calibrated_readings import context

from incident_platform.buildings.reports.smoke_observation_intake import (
    SmokeObservation,
    SmokeObservationIntake,
)
from incident_platform.scenario.scheduler import SubmissionResult


def observation(active=True):
    return SmokeObservation(room_id="room",source_id="indicator",active=active,
        observed_at="2026-11-30T09:00:00Z",simulation_second=10)


@pytest.mark.asyncio
async def test_indicator_is_saved_before_queue_and_needs_no_temperature(monkeypatch,tmp_path):
    events=[]; stored=[]
    class Ingestion:
        def __init__(self, store): pass
        async def ingest(self,record,delivery):
            events.append("persisted_alert");stored.append((record,delivery))
            return SubmissionResult("accepted",{})
    monkeypatch.setattr("incident_platform.buildings.reports.smoke_observation_intake.EvidenceIngestionService",Ingestion)
    async def enqueue(*args):events.append("queued");return True
    queue=SimpleNamespace(enqueue=AsyncMock(side_effect=enqueue))
    service=SmokeObservationIntake(store=SimpleNamespace(current_state=AsyncMock(return_value=None)),
        queue=queue,run=context().run,incident_id="practice_"+"a"*32,floors={"room":"floor"},folder=tmp_path)
    assert await service.receive(observation(False)) is None
    queue.enqueue.assert_not_awaited()
    result=await service.receive(observation())
    assert events==["persisted_alert","queued"]
    assert result.observed_at==observation().observed_at
    await service.receive(observation())
    assert len(stored)==1
    record,_delivery=stored[0]
    assert record.payload["smoke_reported"]=={"status":"known","value":True}
    assert "origin" not in str(record.model_dump())
    assert not any(key in record.payload for key in ("seed","schedule","temperature","co","future"))
    assert record.entity_refs==("room",)


def test_hidden_origin_and_future_fields_are_rejected():
    for field in ("origin_room_id","seed","schedule","future_commands"):
        with pytest.raises(ValidationError):
            SmokeObservation.model_validate({**observation().model_dump(),field:"hidden"})


@pytest.mark.asyncio
async def test_equal_observation_prefixes_ignore_hidden_simulation_origin(monkeypatch,tmp_path):
    stored=[]
    class Ingestion:
        def __init__(self, store):pass
        async def ingest(self,record,delivery):
            stored.append(record);return SubmissionResult("accepted",{})
    monkeypatch.setattr("incident_platform.buildings.reports.smoke_observation_intake.EvidenceIngestionService",Ingestion)
    from incident_platform.buildings.simulation.observations import now_utc
    at=now_utc()
    monkeypatch.setattr("incident_platform.buildings.reports.smoke_observation_intake.now_utc",lambda:at)
    for hidden in ("room_a","room_b"):
        service=SmokeObservationIntake(store=SimpleNamespace(current_state=AsyncMock(return_value=None)),
            queue=None,run=context().run,incident_id="practice_"+"b"*32,floors={"room":"floor"},folder=tmp_path/hidden)
        await service.receive(observation(False));await service.receive(observation())
    assert stored[0]==stored[1]


def test_co_sample_causality_room_and_point_are_checked():
    from incident_platform.buildings.simulation.zone_tracer import TracerSample
    sample = TracerSample(point_id="co_room",room_id="room",observed_at="2026-11-30T08:59:59Z",value=0.4)
    assert observation().model_copy(update={"co_samples":(sample,)}).co_samples[0].unit == "ppm"
    for changed in [sample.model_copy(update={"room_id":"other"}),
                    sample.model_copy(update={"observed_at":"2026-11-30T09:00:01Z"})]:
        with pytest.raises(ValidationError):
            SmokeObservation.model_validate({**observation().model_dump(), "co_samples":[changed]})


@pytest.mark.asyncio
async def test_alert_contains_only_current_co_samples_and_does_not_wait_for_co(monkeypatch,tmp_path):
    from incident_platform.buildings.simulation.zone_tracer import TracerSample
    stored=[]
    class Ingestion:
        def __init__(self,store): pass
        async def ingest(self,record,delivery):
            stored.append(record); return SubmissionResult("accepted",{})
    monkeypatch.setattr("incident_platform.buildings.reports.smoke_observation_intake.EvidenceIngestionService",Ingestion)
    service=SmokeObservationIntake(store=SimpleNamespace(current_state=AsyncMock(return_value=None)),
        queue=None,run=context().run,incident_id="practice_"+"c"*32,floors={"room":"floor"},folder=tmp_path)
    samples=(TracerSample(point_id="co_room",room_id="room",observed_at="2026-11-30T08:59:59Z",value=0.4),
             TracerSample(point_id="co_room",room_id="room",observed_at="2026-11-30T09:00:00Z",value=0.5))
    await service.receive(SmokeObservation.model_validate({**observation().model_dump(),"co_samples":samples}))
    assert [row["value"] for row in stored[0].payload["co_samples"]]==[0.4,0.5]
    assert stored[0].payload["detector_point"]["status"]=="active"
    assert "not BOPTEST" in stored[0].payload["co_provenance"]
