"""Persist observed safety indicators and queue analysis after the immediate alert.

The source publishes an indicator, not an incident or an analysis request. Hidden
illustration origin, future state and random generator data never enter here.
"""
import os
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import StrictBool, model_validator
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.demo_reports import DemoReportView
from incident_platform.buildings.reports.incident_context import (
    IndicatorObservation,
    ReportBuildingContext,
    SourceState,
)
from incident_platform.buildings.reports.practice_intake import IncidentEvidenceStore
from incident_platform.buildings.simulation.observations import BuildingRun, now_utc
from incident_platform.buildings.simulation.telemetry import Second
from incident_platform.buildings.simulation.zone_tracer import TracerSample
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.json_values import copy_plain_json
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import EvidenceKind, EvidenceWithSource
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceIngestionService,
)
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.scheduler import SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE


class SmokeObservation(DesignRecord):
    room_id: StableId
    source_id: StableId
    active: StrictBool
    observed_at: UtcTimestamp
    simulation_second: Second
    illustration: Literal[True] = True
    co_samples: tuple[TracerSample, ...] = ()

    @model_validator(mode="after")
    def check_samples(self) -> "SmokeObservation":
        times = [datetime.fromisoformat(item.observed_at) for item in self.co_samples]
        if (any(item.room_id != self.room_id for item in self.co_samples)
            or any(time > datetime.fromisoformat(self.observed_at) for time in times)
            or times != sorted(set(times))
            or len({item.point_id for item in self.co_samples}) > 1):
            raise ValueError("CO samples must be ordered observations of this room and point, available by the indicator time.")
        return self


class SmokeContext:
    def __init__(self, run: BuildingRun, rooms: frozenset[str]) -> None:
        self.run, self.rooms = run, rooms

    async def save(self, connection: AsyncConnection, accepted: AcceptedEvidence, received: datetime) -> None:
        record = accepted.record
        if (not isinstance(record, EvidenceWithSource) or record.modality != "sensor"
            or len(record.entity_refs) != 1 or record.entity_refs[0] not in self.rooms
            or copy_plain_json(record.payload.get("smoke_reported")) != {"status": "known", "value": True}
            or record.payload.get("illustration") is not True
            or datetime.fromisoformat(record.observed_at) > received):
            raise ValueError("The saved indicator must match an already observed registered location.")
        observation = SmokeObservation.model_validate({
            "room_id": record.entity_refs[0], "source_id": record.source_id, "active": True,
            "observed_at": record.observed_at, "simulation_second": record.payload.get("simulation_second"),
            "co_samples": record.payload.get("co_samples", ())})
        indicator = IndicatorObservation(room_id=record.entity_refs[0], source_id=record.source_id,
            signal="smoke_reported", value=True, observed_at=record.observed_at, illustration=True)
        context = ReportBuildingContext(run=self.run, report_received_at=record.received_at,
            intake_received_at=received.isoformat(), read_at=received.isoformat(),
            through_simulation_second=observation.simulation_second, source_state=SourceState.CURRENT, source_end=None,
            paths=(), equipment_outside_rooms=(), latest=(), history=(), indicators=(indicator,),
            observation_basis="published_controller")
        await BuildingObservationStore.save_context(connection, accepted.delivery.run_id,
            record.evidence_id, self.run.run_id, context.model_dump(mode="json"))


class SmokeObservationIntake:
    def __init__(self, *, store: PostgresStore, queue: BuildingAnalysisQueue | None,
                 run: BuildingRun, incident_id: str, floors: dict[str, str], folder: Path) -> None:
        self.store, self.queue, self.run = store, queue, run
        self.incident_id, self.floors, self.folder = incident_id, floors, folder
        self.context = SmokeContext(run, frozenset(floors))
        self.saved: dict[str, DemoReportView] = {}
        self.pending: dict[str, tuple[EvidenceWithSource, EvidenceDelivery, DemoReportView]] = {}
        self.sequence = 0
        self.queued: set[str] = set()

    async def start(self) -> None:
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.folder.stat().st_uid != os.getuid() or self.folder.stat().st_mode & 0o077:
            raise ValueError("Use a private safety-observation folder.")
        await BuildingObservationStore(self.store.engine).start(self.run)

    async def receive(self, observation: SmokeObservation) -> DemoReportView | None:
        if (observation.room_id not in self.floors
            or datetime.fromisoformat(observation.observed_at) > now_utc()):
            raise ValueError("The indicator location or observation time is invalid.")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.folder / "smoke-observations.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(write_stable_json(observation.model_dump(mode="json")) + b"\n")
        if not observation.active:
            return None
        key = observation.room_id
        if key not in self.saved:
            if key not in self.pending:
                state = await self.store.current_state(self.incident_id, self.incident_id)
                self.sequence = len(state.evidence_refs) + 1 if state is not None else 1
                evidence_id = f"smoke_indicator_{self.sequence}"
                received = now_utc().isoformat()
                text = "Simulated smoke indicator activated. Follow the site's safety response; do not wait for source identification. Temperature is not measured by this exercise. Any attached CO samples come from a separate simulated zone mass balance, not BOPTEST or a physical CO sensor."
                record = EvidenceWithSource.model_validate({
                    "schema_id": EvidenceKind.WITH_SOURCE, "evidence_id": evidence_id,
                    "source_id": observation.source_id, "modality": "sensor", "entity_refs": (key,),
                    "observed_at": observation.observed_at, "received_at": received,
                    "payload": {"text": text, "illustration": True, "simulation_second": observation.simulation_second,
                        "building_id": self.run.source.building_id, "building_hash": self.run.source.building_hash,
                        "floor_id": self.floors[key], "smoke_reported": {"status": "known", "value": True},
                        "detector_point": {"id": observation.source_id, "label": "Smoke indicator", "status": "active"},
                        "co_samples": [item.model_dump(mode="json") for item in observation.co_samples],
                        "co_provenance": "Educational well-mixed zone mass balance with declared synthetic exchange; not BOPTEST CO. No physical exposure threshold is asserted."},
                    "raw_ref": f"observation:{self.run.run_id}/{observation.source_id}/{evidence_id}",
                    "processing_steps": [{"operation": "read_fire_illustration", "producer": "observed_safety_indicator"}],
                    "parent_evidence_ids": (),
                })
                delivery = EvidenceDelivery.model_validate({"run_id": self.incident_id,
                    "scenario_id": "fire_smoke_illustration", "scenario_input_id": "practice_reports",
                    "event_id": f"deliver_{evidence_id}", "sequence": self.sequence})
                view = DemoReportView(id=evidence_id, entity_id=key, source="sensor", origin="simulation",
                    simulation_second=observation.simulation_second, observed_at=observation.observed_at,
                    received_at=received, text=text)
                self.pending[key] = record, delivery, view
            record, delivery, view = self.pending[key]
            ingestion = EvidenceIngestionService(IncidentEvidenceStore(self.store, self.context, now_utc()))
            result = await ingestion.ingest(record, delivery)
            if result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
                raise ValueError("The safety observation could not be saved.")
            self.saved[key] = view
            del self.pending[key]
        view = self.saved[key]
        # The durable alert is already available before the independent worker can run.
        if self.queue is not None and key not in self.queued:
            await self.queue.enqueue(self.incident_id, view.id, None)
            self.queued.add(key)
        return view
