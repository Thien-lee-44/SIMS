"""Serve the simulator controls on the operator's loopback viewer."""

from asyncio import Event, TaskGroup, wait_for
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import (
    AbstractAsyncContextManager,
    AbstractContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
)
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from typing import Annotated
from uuid import uuid4

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi import Path as RoutePath
from fastapi.staticfiles import StaticFiles
from pydantic import JsonValue
from starlette.concurrency import run_in_threadpool

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingScene, BuildingSource, build_scene
from incident_platform.buildings.design.spec import building_spec_hash, load_building_spec
from incident_platform.buildings.reports.incident_context import IncidentBuildingContext
from incident_platform.buildings.reports.practice_intake import PracticeIntake, open_practice_intake
from incident_platform.buildings.reports.reading_map import ReadingMap, load_reading_map
from incident_platform.buildings.simulation.boptest import (
    SimulationOutcomeUnknown,
    loopback_url,
    open_test,
)
from incident_platform.buildings.simulation.collect_readings import (
    CollectionStatus,
    CollectReadings,
    ReadingsNotSaved,
)
from incident_platform.buildings.simulation.observations import BuildingRun, ObservationBatch
from incident_platform.buildings.simulation.operate_building import (
    FanCommand,
    FanUnavailable,
    OperateBuilding,
    SimulationMoved,
    SimulationReadings,
)
from incident_platform.buildings.simulation.recording import (
    ProvisionedCase,
    RunSchedule,
    check_build,
)
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.api_router import IngestEvidence, create_evidence_router
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.persistence import PostgresStore
from incident_platform.persistence.building_observations import BuildingObservationStore
from incident_platform.scenario.scheduler import SubmissionResult

HOST = "127.0.0.1"
CONNECTION_CHECK_SECONDS = 10


class ViewerReadings(SimulationReadings):
    collection_status: CollectionStatus | None


class SimulationView(DesignRecord):
    scene: BuildingScene
    input_ids: tuple[StableId, ...]
    readings: ViewerReadings
    practice_enabled: bool
    collect_every_seconds: int | None
    step_seconds: int | None = None


@dataclass(frozen=True, slots=True)
class ObservationSettings:
    map_folder: Path
    collect_every_seconds: int
    add_incident_context: bool


@dataclass(frozen=True, slots=True)
class ObservedBuilding:
    collector: CollectReadings
    intake: IngestEvidence
    collect_every_seconds: int


@asynccontextmanager
async def open_observed_building(
    database_url: str, settings: ObservationSettings, source: BuildingSource,
    case: ProvisionedCase, signal_hash: str, reading_map: ReadingMap, simulation: OperateBuilding,
    *, run_id: str | None = None, schedule: RunSchedule | None = None,
    signals: SignalMap | None = None,
    build_report_delivery: Callable[[IngestEvidence, IngestEvidence, BuildingRun], Callable[[ObservationBatch, int], Awaitable[None]]] | None = None,
    on_step_completed: Callable[[int, str, str, float], None] | None = None,
    controls_at_tick: Callable[[int], dict[str, JsonValue]] | None = None,
) -> AsyncIterator[ObservedBuilding]:
    store = PostgresStore.from_url(database_url)
    try:
        run = BuildingRun(
            run_id=run_id or f"building_{uuid4().hex}", source=source, source_id=case.testcase,
            signal_map_checksum=signal_hash, model_checksum=case.fmu_checksum,
            origin=simulation.origin.isoformat(), step_seconds=simulation.step_seconds,
            collect_every_seconds=settings.collect_every_seconds,
        )
        context = IncidentBuildingContext(run, reading_map, observation_basis="published_controller") if settings.add_incident_context else None
        intake = PracticeIntake(store, context).ingest
        collector = CollectReadings(
            simulation, run, BuildingObservationStore(store.engine),
            schedule=schedule, signals=signals,
            on_saved_reading=build_report_delivery(intake, PracticeIntake(store).ingest, run) if build_report_delivery is not None else None,
            on_step_completed=on_step_completed, controls_at_tick=controls_at_tick,
        )
        if schedule is None:
            await collector.start()
        yield ObservedBuilding(collector, intake, run.collect_every_seconds)
    finally:
        await store.close()


async def _keep_simulation_open(simulation: OperateBuilding, stop: Event) -> None:
    while not stop.is_set():
        try:
            await wait_for(stop.wait(), timeout=CONNECTION_CHECK_SECONDS)
        except TimeoutError:
            if not await run_in_threadpool(simulation.check_connection):
                break


def check_operator_access(request: Request, response: Response, authority: str, access_key: str, *,
                          clients: frozenset[str] = frozenset((HOST,))) -> None:
    supplied = request.headers.get("authorization", "")
    if (
        request.client is None or request.client.host not in clients
        or request.headers.get("host") != authority
        or not supplied.isascii() or not compare_digest(supplied, "Bearer " + access_key)
    ):
        raise HTTPException(403, "Open the operator link for this simulation.")
    if request.method in ("POST", "PUT") and request.headers.get("origin") != f"http://{authority}":
        raise HTTPException(403, "Send commands from the simulation viewer.")
    response.headers["Cache-Control"] = "no-store"


def create_simulation_view(
    *,
    scene: BuildingScene,
    signals: SignalMap,
    open_simulation: Callable[[], AbstractContextManager[OperateBuilding]],
    web: Path,
    port: int,
    access_key: str,
    open_intake: Callable[[], AbstractAsyncContextManager[IngestEvidence]] | None = None,
    open_observed: Callable[[OperateBuilding], AbstractAsyncContextManager[ObservedBuilding]] | None = None,
) -> FastAPI:
    authority = f"{HOST}:{port}"

    @asynccontextmanager
    async def serving(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as setup:
            simulation = setup.enter_context(open_simulation())
            app.state.simulation = simulation
            observed = await setup.enter_async_context(open_observed(simulation)) if open_observed is not None else None
            app.state.observed = observed
            if observed is not None:
                app.state.practice_intake = observed.intake
            elif open_intake is not None:
                app.state.practice_intake = await setup.enter_async_context(open_intake())
            stop = Event()
            async with TaskGroup() as tasks:
                if observed is None:
                    tasks.create_task(_keep_simulation_open(simulation, stop))
                else:
                    tasks.create_task(observed.collector.collect(stop))
                try:
                    yield
                finally:
                    stop.set()

    app = FastAPI(lifespan=serving, openapi_url=None, redoc_url=None, docs_url=None)

    def check_operator(request: Request, response: Response) -> OperateBuilding:
        check_operator_access(request, response, authority, access_key)
        simulation: OperateBuilding = request.app.state.simulation
        return simulation

    def viewer_readings(request: Request, readings: SimulationReadings) -> ViewerReadings:
        observed: ObservedBuilding | None = request.app.state.observed
        return ViewerReadings(
            confirmed=readings.confirmed, frame=readings.frame, previous_frame=readings.previous_frame,
            fans=readings.fans, collection_status=observed.collector.status() if observed is not None else None,
        )

    @app.get("/simulation")
    def view(request: Request, simulation: Annotated[OperateBuilding, Depends(check_operator)]) -> SimulationView:
        observed: ObservedBuilding | None = request.app.state.observed
        return SimulationView(
            scene=scene, input_ids=tuple(dict.fromkeys(item.entity_id for item in signals.inputs)),
            readings=viewer_readings(request, simulation.readings()),
            practice_enabled=open_intake is not None or observed is not None,
            collect_every_seconds=observed.collect_every_seconds if observed is not None else None,
            step_seconds=simulation.step_seconds,
        )

    @app.put("/simulation/fans/{entity_id}")
    async def switch_fan(
        request: Request,
        entity_id: Annotated[StableId, RoutePath()],
        command: FanCommand,
        simulation: Annotated[OperateBuilding, Depends(check_operator)],
    ) -> ViewerReadings:
        try:
            observed: ObservedBuilding | None = request.app.state.observed
            readings = (await observed.collector.set_fan(entity_id, command) if observed is not None
                        else await run_in_threadpool(simulation.set_fan, entity_id, command))
            return viewer_readings(request, readings)
        except FanUnavailable as error:
            raise HTTPException(404, str(error)) from error
        except SimulationMoved as error:
            raise HTTPException(409, str(error)) from error
        except (SimulationOutcomeUnknown, ReadingsNotSaved) as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/simulation/readings")
    def read_simulation_readings(
        request: Request, simulation: Annotated[OperateBuilding, Depends(check_operator)],
    ) -> ViewerReadings:
        return viewer_readings(request, simulation.readings())

    if open_intake is not None or open_observed is not None:
        async def save_practice_report(record: AnyEvidenceRecord, delivery: EvidenceDelivery) -> SubmissionResult:
            intake: IngestEvidence = app.state.practice_intake
            return await intake(record, delivery)

        app.include_router(create_evidence_router(save_practice_report), dependencies=[Depends(check_operator)])
    app.mount("/", StaticFiles(directory=web, html=True))
    return app


def serve_simulation(
    *, address: str, design_file: Path, scene_file: Path, signal_file: Path,
    build: Path, provision_file: Path, web: Path, port: int, practice_database: str | None = None,
    observations: ObservationSettings | None = None,
) -> None:
    design = load_building_spec(design_file.read_bytes())
    scene = BuildingScene.model_validate(strict_json_loads(scene_file.read_bytes()))
    signal_bytes = signal_file.read_bytes()
    signals = SignalMap.model_validate(strict_json_loads(signal_bytes))
    case = ProvisionedCase.model_validate(strict_json_loads(provision_file.read_bytes()))
    check_build(build, signal_bytes, signals, case)
    expected = (design.building_id, design.design_revision, building_spec_hash(design))
    if (
        (scene.building_id, scene.design_revision, scene.building_hash) != expected
        or (signals.building_id, signals.design_revision, signals.building_hash) != expected
        or scene != build_scene(design, scene)
    ):
        raise ValueError("Choose the design, scene and signal map from the same building.")
    if not (web / "index.html").is_file():
        raise ValueError("Build the web viewer before starting this command.")
    if not 1 <= port <= 65535:
        raise ValueError("Use a port from 1 through 65535.")
    if observations is not None and (practice_database is None or observations.collect_every_seconds <= 0):
        raise ValueError("Set an exercise database and a positive collection interval.")
    base_url = loopback_url(address)

    @contextmanager
    def open_simulation() -> Iterator[OperateBuilding]:
        with (
            httpx.Client(base_url=base_url, timeout=45, trust_env=False) as client,
            open_test(client, case.testcase) as simulator,
        ):
            yield OperateBuilding(simulator, design, signals)

    access_key = token_urlsafe(32)
    open_intake = partial(open_practice_intake, practice_database) if practice_database is not None else None
    open_observed = None
    if observations is not None and practice_database is not None:
        source = BuildingSource.model_validate(scene.model_dump(exclude={"axes", "objects"}))
        reading_map = load_reading_map(observations.map_folder, design, source, signals)
        open_observed = partial(
            open_observed_building, practice_database, observations, source,
            case, hash_bytes(signal_bytes), reading_map,
        )
        open_intake = None
    app = create_simulation_view(
        scene=scene, signals=signals, open_simulation=open_simulation,
        web=web, port=port, access_key=access_key, open_intake=open_intake, open_observed=open_observed,
    )
    print(f"Open the operator viewer at http://{HOST}:{port}/#simulation={access_key}", flush=True)
    uvicorn.run(app, host=HOST, port=port, proxy_headers=False, access_log=False)
