"""Save illustrative fire reports through the existing incident intake."""

from asyncio import Lock
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from random import Random
from secrets import randbits
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import UUID4, Field, StrictInt
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.reports.demo_reports import DemoReportView, OperatorReportConflict
from incident_platform.buildings.reports.practice_intake import PRACTICE_REPORTS
from incident_platform.buildings.reports.smoke_observation_intake import (
    SmokeObservation,
    SmokeObservationIntake,
)
from incident_platform.buildings.simulation.benchmark_runtime import write_benchmark_record
from incident_platform.buildings.simulation.demo_catalog import BuildingDemoCatalog, SelectedDemo
from incident_platform.buildings.simulation.fire_smoke import (
    MAX_ADVANCE_SECONDS,
    MAX_EXERCISE_SECONDS,
    SmokeAirflow,
    SmokeIllustration,
    VerticalSmokeRoute,
)
from incident_platform.buildings.simulation.observations import now_utc
from incident_platform.buildings.simulation.zone_tracer import (
    TracerConditions,
    TracerSample,
    ZoneTracer,
)
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId
from incident_platform.evidence.model import EvidenceKind, EvidenceWithSource
from incident_platform.ingestion.api_router import IngestEvidence
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.persistence.errors import PersistenceError
from incident_platform.scenario.scheduler import SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE

FIRE_EXERCISE = "fire_smoke_illustration"
ILLUSTRATED_DETECTION_DEPTH_M = 0.05
ILLUSTRATED_START_PROBABILITY = 1 / 60
SCENARIO_EXCHANGES_PER_HOUR = 0.5
SCENARIO_TRACER_SOURCE_MOL_S = 0.0005


class FireChoice(DesignRecord):
    building_id: StableId
    room_id: StableId
    open_ids: tuple[StableId, ...] = ()
    airflow: tuple[SmokeAirflow, ...] = ()


class FireStep(DesignRecord):
    run_id: StableId
    through_second: Annotated[StrictInt, Field(ge=0, le=MAX_EXERCISE_SECONDS)]


class FireReport(DesignRecord):
    run_id: StableId
    room_id: StableId
    text: Annotated[str, Field(min_length=1, max_length=2000)]


class FireExercise:
    def __init__(self, choice: SelectedDemo, start: FireChoice, request_id: UUID,
                 intake: IngestEvidence, sensor_intake: SmokeObservationIntake,
                 vertical_routes: tuple[VerticalSmokeRoute, ...] = (), *,
                 generator: Random | None = None) -> None:
        self.choice = choice
        self.start = start
        self.request_id = request_id
        self.run_id = sensor_intake.incident_id
        self.sensor_intake = sensor_intake
        self.second = 0
        self.seed = randbits(64)
        self.generator = generator if generator is not None else Random(self.seed)
        self.activated = False
        self.onset_second: int | None = None
        write_benchmark_record(sensor_intake.folder / "truth.json", write_stable_json({
            "seed": str(self.seed), "origin_room_id": start.room_id, "generator": "online_tick_hazard",
            "probability_per_tick": ILLUSTRATED_START_PROBABILITY, "onset_second": None}))
        self.model = SmokeIllustration.from_design(
            choice.design, start.room_id, frozenset(start.open_ids), vertical_routes, start.airflow)
        # Volume comes from checked design geometry; exchange is a separate scenario assumption.
        self.tracers = {room.id: ZoneTracer(TracerConditions(
            volume_m3=room.area * room.height,
            exchange_m3_s=room.area * room.height * SCENARIO_EXCHANGES_PER_HOUR / 3600,
        )) for room in self.model.rooms.values()}
        self.tracer_generator = Random(self.seed ^ 0x434F)
        self.tracer_source = 0.0
        self.co_samples: dict[str, list[TracerSample]] = {room: [] for room in self.model.rooms}
        self.observations: dict[str, SmokeObservation] = {}
        write_benchmark_record(sensor_intake.folder / "tracer-conditions.json", write_stable_json({
            "model": "well_mixed_zone_tracer", "volume_basis": "checked_design_polygon_times_height",
            "exchange_basis": "synthetic_scenario_not_BOPTEST_supply", "exchange_per_hour": SCENARIO_EXCHANGES_PER_HOUR,
            "source_basis": "synthetic_educational_molar_source_not_combustion",
            "nominal_source_mol_s": SCENARIO_TRACER_SOURCE_MOL_S,
            "rooms": {key: asdict(value.conditions) for key, value in self.tracers.items()}}))
        self.intake = intake
        self.reports: dict[str, DemoReportView] = {}
        self.waiting: dict[str, tuple[EvidenceWithSource, EvidenceDelivery, DemoReportView]] = {}
        self.detected: set[str] = set()
        self.lock = Lock()

    def view(self) -> dict[str, object]:
        return {
            "scene": self.choice.scene.model_dump(mode="json"),
            "run": {"run_id": self.run_id, "incident_id": self.run_id,
                    "status": "completed" if self.second >= MAX_EXERCISE_SECONDS else "running",
                    "reports": [{**report.model_dump(mode="json"), "illustration": True} for report in self.reports.values()]},
            "second": self.second, "origin_room_id": self.model.origin,
            "open_ids": sorted(self.model.opened), "layers": self.model.layers(),
            "co_readings": [items[-1].model_dump(mode="json") for room, items in self.co_samples.items()
                            if items and room in self.detected],
            "max_seconds": MAX_EXERCISE_SECONDS, "max_step_seconds": MAX_ADVANCE_SECONDS,
            "airflow": [flow.model_dump(mode="json") for flow in self.model.airflow],
            "description": "Uncalibrated smoke illustration. Not BOPTEST readings or a fire-safety prediction.",
        }

    async def report(self, room_id: str, text: str, request_id: UUID) -> None:
        if room_id not in self.model.rooms or not text.strip():
            raise ValueError("Choose a room and describe the observation.")
        evidence_id = f"fire_person_{request_id.hex}"
        old = self.reports.get(evidence_id)
        if old is not None:
            if old.entity_id != room_id or old.text != text.strip():
                raise OperatorReportConflict("Use a new request key for a different report.")
            return
        waiting = self.waiting.get(evidence_id)
        if waiting and (waiting[2].entity_id != room_id or waiting[2].text != text.strip()):
            raise OperatorReportConflict("Use a new request key for a different report.")
        await self._save(evidence_id, room_id, text.strip(), person=True)

    async def advance(self, through: int) -> None:
        if not self.second <= through <= min(MAX_EXERCISE_SECONDS, self.second + MAX_ADVANCE_SECONDS):
            raise ValueError("Advance by at most ten simulation seconds.")
        await self._detect()
        while self.second < through:
            self.second += 1
            if not self.activated and self.generator.random() < ILLUSTRATED_START_PROBABILITY:
                self.activated = True
                self.onset_second = self.second
                write_benchmark_record(self.sensor_intake.folder / "realized-onset.json", write_stable_json({
                    "onset_second": self.second, "applied_at": now_utc().isoformat()}))
            if self.activated:
                self.model.advance(self.model.second + 1)
            # Slowly changing source, independent of drawing opacity or detector status.
            target = SCENARIO_TRACER_SOURCE_MOL_S * self.tracer_generator.uniform(0.7, 1.3) if self.activated else 0.0
            self.tracer_source += (target - self.tracer_source) / 10
            for room, tracer in self.tracers.items():
                tracer.advance(1, self.tracer_source if room == self.model.origin else 0.0)
            await self._detect()

    async def _detect(self) -> None:
        depths = {str(layer["room_id"]): float(layer["depth_m"]) for layer in self.model.layers()}
        observed_at = now_utc().isoformat()
        for room_id in self.model.rooms:
            previous = self.observations.get(room_id)
            if previous is not None and previous.simulation_second == self.second:
                observation = previous
            else:
                concentration = self.tracers[room_id].ppm
                assert concentration is not None
                sample = TracerSample(point_id=f"co_point_{room_id}", room_id=room_id,
                    observed_at=observed_at, value=concentration)
                samples = self.co_samples[room_id]
                samples.append(sample)
                # The alert carries only observations that have already arrived, with first/last endpoints.
                endpoints = (samples[0], sample) if len(samples) > 1 else (sample,)
                observation = SmokeObservation(room_id=room_id, source_id=f"illustrated_indicator_{room_id}",
                    active=depths.get(room_id, 0.0) >= ILLUSTRATED_DETECTION_DEPTH_M,
                    observed_at=observed_at, simulation_second=self.second, co_samples=endpoints)
                self.observations[room_id] = observation
            view = await self.sensor_intake.receive(observation)
            if view is not None:
                self.reports[view.id] = view
                self.detected.add(room_id)

    async def _save(self, evidence_id: str, room_id: str, text: str, *, person: bool) -> None:
        waiting = self.waiting.get(evidence_id)
        if self.waiting and waiting is None:
            raise ValueError("Retry the unconfirmed report before sending another one.")
        if waiting is None:
            time = now_utc().isoformat()
            source = "fire_observer" if person else "illustrated_smoke_indicator"
            record = EvidenceWithSource.model_validate({
                "schema_id": EvidenceKind.WITH_SOURCE, "evidence_id": evidence_id,
                "source_id": source, "modality": "field_report" if person else "sensor",
                "entity_refs": (room_id,), "observed_at": time, "received_at": time,
                "payload": {"text": text, "simulation_second": self.second,
                            "illustration": True, "building_id": self.choice.scene.building_id,
                            "building_hash": self.choice.scene.building_hash,
                            "floor_id": self.model.rooms[room_id].floor_id,
                            "smoke_reported": {"status":"known","value":True} if not person else {"status":"unknown"}},
                "raw_ref": f"simulation:{FIRE_EXERCISE}/{source}/{evidence_id}",
                "processing_steps": [{"operation": "read_fire_illustration", "producer": "building_viewer"}],
                "parent_evidence_ids": (),
            })
            delivery = EvidenceDelivery.model_validate({
                "run_id": self.run_id, "scenario_id": FIRE_EXERCISE,
                "scenario_input_id": PRACTICE_REPORTS, "event_id": f"deliver_{evidence_id}",
                "sequence": len(self.reports) + 1,
            })
            report = DemoReportView(
                id=evidence_id, entity_id=room_id, source="operator_report" if person else "sensor",
                origin="operator" if person else "simulation", simulation_second=self.second,
                observed_at=record.observed_at, received_at=record.received_at, text=text,
            )
            waiting = record, delivery, report
            self.waiting[evidence_id] = waiting
        record, delivery, report = waiting
        result = await self.intake(record, delivery)
        if result.status not in (SUBMISSION_ACCEPTED, SUBMISSION_DUPLICATE):
            raise ValueError("The illustrated report was rejected by incident intake.")
        self.reports[evidence_id] = report
        del self.waiting[evidence_id]


def fire_router(catalog: BuildingDemoCatalog, work: Path,
                open_sensor_intake: Callable[[SelectedDemo], Awaitable[SmokeObservationIntake]]) -> APIRouter:
    router = APIRouter(prefix="/simulation/fire")
    active: FireExercise | None = None
    starting = Lock()

    def select(building_id: str) -> SelectedDemo:
        return catalog.select_building(building_id, work / building_id)

    @router.get("/building/{building_id}")
    async def building(building_id: StableId) -> dict[str, object]:
        try:
            choice = await run_in_threadpool(select, building_id)
        except (ValueError, OSError) as error:
            raise HTTPException(422, "The checked building design is unavailable.") from error
        try:
            model = SmokeIllustration.from_design(
                choice.design, next(room.entity_id for room in choice.design.spaces if room.kind == "room"),
                frozenset(), choice.profile.smoke_routes)
        except ValueError as error:
            raise HTTPException(422, "The registered smoke routes do not match this building.") from error
        return {"scene": choice.scene.model_dump(mode="json"),
                "openings": [{"id": link.id, "rooms": [link.first, link.second],
                              "floors": [model.rooms[link.first].floor_id, model.rooms[link.second].floor_id],
                              "vertical": link.vertical} for link in model.openings]}

    @router.get("")
    async def current() -> dict[str, object] | None:
        return active.view() if active is not None else None

    @router.post("")
    async def start(request: Request, choice: FireChoice,
                    idempotency_key: Annotated[UUID4, Header()]) -> dict[str, object]:
        nonlocal active
        async with starting:
            if active is not None and active.request_id == idempotency_key:
                if active.start != choice:
                    raise HTTPException(409, "Use a new request key for a different exercise.")
                return active.view()
            try:
                selected = await run_in_threadpool(select, choice.building_id)
                sensor_intake = await open_sensor_intake(selected)
                active = FireExercise(selected, choice, idempotency_key, request.app.state.fire_intake,
                                      sensor_intake, selected.profile.smoke_routes)
            except (ValueError, OSError) as error:
                raise HTTPException(422, "Choose a checked building, room and its access links.") from error
            return active.view()

    def exercise(run_id: str) -> FireExercise:
        if active is None or active.run_id != run_id:
            raise HTTPException(409, "This illustration is no longer the active exercise.")
        return active

    @router.get("/analysis/{run_id}")
    async def analysis(request: Request, run_id: StableId) -> dict[str, object]:
        current = exercise(run_id)
        attempts = await request.app.state.building_analysis.attempts(current.run_id)
        queue = current.sensor_intake.queue
        return {"attempts": [attempt.model_dump(mode="json") for attempt in attempts],
                "automatic_analysis": await queue.status(current.sensor_intake.run.run_id) if queue else {}}

    @router.post("/advance")
    async def advance(step: FireStep) -> dict[str, object]:
        current = exercise(step.run_id)
        async with current.lock:
            try:
                await current.advance(step.through_second)
            except ValueError as error:
                raise HTTPException(409, str(error)) from error
            except (OSError, SQLAlchemyError, PersistenceError) as error:
                raise HTTPException(503, "Report storage is unavailable. Retry this step.") from error
            return current.view()

    @router.post("/reports")
    async def report(item: FireReport, idempotency_key: Annotated[UUID4, Header()]) -> dict[str, object]:
        current = exercise(item.run_id)
        async with current.lock:
            try:
                await current.report(item.room_id, item.text, idempotency_key)
            except ValueError as error:
                raise HTTPException(409, str(error)) from error
            except (OSError, SQLAlchemyError, PersistenceError) as error:
                raise HTTPException(503, "Report storage is unavailable. Retry the same report.") from error
            return current.view()

    return router
