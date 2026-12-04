"""Give the Building page one operator path from selection to analysis."""

import os
from asyncio import Event, Lock, create_task
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from secrets import token_urlsafe
from typing import Annotated
from uuid import uuid4

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import contextmanager_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import UUID4, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.concurrency import run_in_threadpool

from incident_platform.buildings.analysis.analysis_sources import read_source_file
from incident_platform.buildings.analysis.automatic_analysis import AutomaticAnalysis
from incident_platform.buildings.analysis.building_analysis import (
    BuildingAnalysisError,
    BuildingAnalysisInstallation,
    BuildingAnalysisService,
    open_building_analysis,
)
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingSource
from incident_platform.buildings.design.spec import BuildingSpec
from incident_platform.buildings.reports.demo_reports import (
    DemoReports,
    DemoReportView,
    OperatorReport,
    OperatorReportConflict,
)
from incident_platform.buildings.reports.observation_intake import ObservationIntake
from incident_platform.buildings.reports.practice_intake import open_practice_intake
from incident_platform.buildings.reports.smoke_observation_intake import SmokeObservationIntake
from incident_platform.buildings.simulation.benchmark_runtime import (
    BenchmarkSetup,
    PreparedBenchmark,
    write_benchmark_record,
)
from incident_platform.buildings.simulation.boptest import open_test
from incident_platform.buildings.simulation.collect_readings import (
    ReportDeliveryFailed,
    ReportDeliveryNotReady,
)
from incident_platform.buildings.simulation.demo_catalog import (
    BuildingDemoCatalog,
    SelectedDemo,
    load_demo_catalog,
)
from incident_platform.buildings.simulation.demo_run import (
    DemoBusy,
    DemoRun,
    DemoRunNotFound,
    DemoRunView,
    DemoSession,
    DemoStatus,
    ReportRoomNotFound,
)
from incident_platform.buildings.simulation.fire_exercise import fire_router
from incident_platform.buildings.simulation.network_access import (
    checked_simulator_url,
    existing_access_key,
    operator_clients,
)
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    ObservationBatch,
)
from incident_platform.buildings.simulation.operate_building import OperateBuilding
from incident_platform.buildings.simulation.recording import ProvisionedCase
from incident_platform.buildings.simulation.service_readiness import wait_for_simulation
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.buildings.simulation.simulation_view import (
    HOST,
    ObservationSettings,
    SimulationView,
    ViewerReadings,
    check_operator_access,
    open_observed_building,
)
from incident_platform.buildings.simulation.stochastic_controls import (
    InstrumentedSimulator,
    StochasticControls,
)
from incident_platform.common.files import write_new_file
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.baselines import Baseline
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.ingestion.api_router import IngestEvidence
from incident_platform.operator_read import (
    OperatorRecords,
    check_private_review_location,
    configured_operator_records,
    create_operator_router,
)
from incident_platform.persistence.building_analysis_queue import BuildingAnalysisQueue
from incident_platform.persistence.building_observations import BuildingSourceEnd
from incident_platform.persistence.log_store import open_run_logs
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.tracing.run_logs import RunLogReceiver, use_run_logs

SAVED_RUN_INDEX_LIMIT = 10000
SAVED_INCIDENT_PAGE_LIMIT = 50
SAVED_ANALYSIS_INVALID = "The saved analysis could not be validated. Check its original records and code revision."


class RunChoice(DesignRecord):
    profile_id: StableId
    scenario_id: StableId


class AnalysisRequest(DesignRecord):
    incident_id: StableId
    configuration: Baseline
    report_id: StableId | None = None


@dataclass(frozen=True, slots=True)
class DemoSettings:
    address: str
    database_url: str
    work_folder: Path
    collect_every_seconds: int
    saved_work_folders: tuple[Path, ...] = ()
    benchmark: BenchmarkSetup | None = None
    operator_clients: frozenset[str] = frozenset((HOST,))


@contextmanager
def _open_simulation(
    address: str, case: ProvisionedCase, design: BuildingSpec, signals: SignalMap, step_seconds: int,
    controls: StochasticControls | None = None,
) -> Iterator[OperateBuilding]:
    with (
        httpx.Client(base_url=address, timeout=45, trust_env=False) as client,
        open_test(client, case.testcase) as simulator,
    ):
        simulator.set_step(step_seconds)
        yield OperateBuilding(InstrumentedSimulator(simulator, controls) if controls is not None else simulator, design, signals)


def _save_run_settings(settings: DemoSettings, choice: SelectedDemo, run_id: str) -> None:
    runs = settings.work_folder / "runs"
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_new_file(runs / f"{run_id}.json", write_stable_json({
        "run_id": run_id,
        "building_id": choice.profile.id,
        "scenario_id": choice.scenario.id,
        "design_checksum": choice.profile.design.checksum,
        "schedule_checksum": choice.scenario.schedule.checksum,
        "model_checksum": choice.provision.fmu_checksum,
        "signal_map_checksum": choice.signal_checksum,
        "step_seconds": choice.schedule.step_seconds,
        "duration_seconds": choice.schedule.duration_seconds,
        "collect_every_seconds": settings.collect_every_seconds,
    }))


def check_saved_run_scope(settings: DemoSettings, run: BuildingRun, *, include_archives: bool = False) -> Path:
    """Match a persisted run marker in an explicitly configured workspace."""
    folders = (settings.work_folder, *settings.saved_work_folders) if include_archives else (settings.work_folder,)
    matched: list[Path] = []
    expected = {
        "run_id": run.run_id, "building_id": run.source.building_id,
        "model_checksum": run.model_checksum, "signal_map_checksum": run.signal_map_checksum,
    }
    for folder in dict.fromkeys(folders):
        path = folder / "runs" / f"{run.run_id}.json"
        try:
            saved = strict_json_loads(read_source_file(path))
        except FileNotFoundError:
            continue
        if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError("The saved incident is outside this demo workspace.")
        matched.append(folder)
    if not matched:
        raise ValueError("The saved incident is outside this demo workspace.")
    return matched[0]


@asynccontextmanager
async def open_demo_session(
    settings: DemoSettings, choice: SelectedDemo, run_id: str,
    save_report: Callable[[str, DemoReportView], None],
    *, benchmark: PreparedBenchmark | None = None,
    analysis_queue: BuildingAnalysisQueue | None = None,
) -> AsyncIterator[DemoSession]:
    await run_in_threadpool(_save_run_settings,
        replace(settings, collect_every_seconds=choice.schedule.step_seconds) if benchmark is not None else settings,
        choice, run_id)
    scene, signals, case = choice.scene, choice.signals, choice.provision
    source = BuildingSource.model_validate(scene.model_dump(exclude={"axes", "objects"}))
    observation_settings = ObservationSettings(choice.map_folder, choice.schedule.step_seconds if benchmark is not None else settings.collect_every_seconds, True)
    reports: DemoReports | None = None
    def connect_reports(intake: IngestEvidence, supporting_intake: IngestEvidence, run: BuildingRun) -> Callable[[ObservationBatch, int], Awaitable[None]]:
        nonlocal reports
        service = ObservationIntake(
            design=choice.design, signals=signals, run=run, reading_map=choice.reading_map,
            intake=intake, supporting_intake=supporting_intake, save_report=save_report,
            queue=analysis_queue,
            decisions_file=settings.work_folder / "observation-decisions" / f"{run_id}.jsonl",
        )
        reports = service.reports
        return service.receive

    def record_step(second: int, submitted_at: str, observed_at: str, elapsed: float) -> None:
        if benchmark is None:
            return
        write_benchmark_record(benchmark.evidence_folder / f"generation-{second}.json",
            write_stable_json({"simulation_start_second": second, "applied_at": submitted_at,
                              "events": benchmark.controls.events, "inputs": benchmark.controls.last_inputs,
                              "sensor_samples": benchmark.controls.sensor_samples}))
        path = benchmark.evidence_folder / "step-times.jsonl"
        descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(write_stable_json({"simulation_start_second": second,
                "command_submitted_at": submitted_at, "response_observed_at": observed_at,
                "monotonic_elapsed_seconds": elapsed}) + b"\n")

    async with (
        contextmanager_in_threadpool(_open_simulation(
            settings.address, case, choice.design, signals, choice.schedule.step_seconds,
            controls=benchmark.controls if benchmark is not None else None,
        )) as simulation,
        open_observed_building(
            settings.database_url,
            observation_settings,
            source,
            case,
            choice.signal_checksum,
            choice.reading_map,
            simulation,
            run_id=run_id,
            schedule=choice.schedule,
            signals=signals,
            build_report_delivery=connect_reports,
            on_step_completed=record_step if benchmark is not None else None,
            controls_at_tick=benchmark.controls.at if benchmark is not None else None,
        ) as observed,
    ):
        if reports is None:
            raise RuntimeError("The building report service did not start.")
        yield DemoSession(scene, signals, simulation, observed, reports)


async def _collect_session(session: DemoSession, stop: Event) -> DemoStatus:
    await session.observed.collector.start()
    outcome = await session.observed.collector.collect(stop)
    return {
        BuildingSourceEnd.COMPLETED: DemoStatus.COMPLETED,
        BuildingSourceEnd.STOPPED: DemoStatus.STOPPED,
    }.get(outcome, DemoStatus.FAILED)


def _read_view(session: DemoSession) -> SimulationView:
    readings = session.simulation.readings()
    return SimulationView(
        scene=session.scene,
        input_ids=tuple(dict.fromkeys(item.entity_id for item in session.signals.inputs)),
        readings=ViewerReadings(
            confirmed=readings.confirmed, frame=readings.frame, previous_frame=readings.previous_frame,
            fans=readings.fans, collection_status=session.observed.collector.status(),
        ),
        practice_enabled=False,
        collect_every_seconds=session.observed.collect_every_seconds,
        step_seconds=session.simulation.step_seconds,
    )


def create_demo_view(
    catalog: BuildingDemoCatalog, settings: DemoSettings, web: Path, port: int, access_key: str,
    installation: BuildingAnalysisInstallation | None = None,
    operator_records: OperatorRecords | None = None,
    operator_engine: AsyncEngine | None = None,
) -> FastAPI:
    analysis_lock = Lock()
    queue_store = PostgresStore.from_url(settings.database_url)
    analysis_queue = BuildingAnalysisQueue(queue_store.engine)
    if installation is not None:
        installation = replace(installation, assess_published_observations=analysis_queue.assessment)

    @asynccontextmanager
    async def open_session(
        choice: SelectedDemo, run_id: str, save_report: Callable[[str, DemoReportView], None],
    ) -> AsyncIterator[DemoSession]:
        prepared = None
        if settings.benchmark is not None:
            if installation is None:
                raise ValueError("Install the checked B3 source search before preparing a benchmark.")
            prepared = await run_in_threadpool(settings.benchmark.prepare, choice, run_id, settings.work_folder)
            choice = prepared.choice

        async with open_demo_session(settings, choice, run_id, save_report,
                                     benchmark=prepared, analysis_queue=analysis_queue if installation is not None else None) as session:
            yield session

    runner = DemoRun(open_session, _collect_session)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            store = PostgresStore.from_url(settings.database_url)
            try:
                async with store.engine.connect() as connection:
                    await connection.execute(text("SELECT 1"))
            finally:
                await store.close()
            async with (
                open_run_logs() as logs,
                open_practice_intake(settings.database_url) as fire_intake,
                open_building_analysis(settings.database_url, installation) as analysis,
            ):
                app.state.fire_intake = fire_intake
                app.state.building_logs = logs
                app.state.building_analysis = analysis
                worker = AutomaticAnalysis(analysis_queue, analysis)
                with use_run_logs(logs) if logs is not None else nullcontext():
                    worker_task = create_task(worker.run()) if installation is not None else None
                try:
                    yield
                finally:
                    await runner.stop(wait=True)
                    worker.stop()
                    if worker_task is not None:
                        await worker_task
        finally:
            await queue_store.close()
            if operator_engine is not None:
                await operator_engine.dispose()

    app = FastAPI(lifespan=lifespan, openapi_url=None, redoc_url=None, docs_url=None)
    app.state.building_logs = None

    def operator(request: Request, response: Response) -> None:
        check_operator_access(request, response, f"{HOST}:{port}", access_key, clients=settings.operator_clients)

    async def log_action(request: Request) -> AsyncIterator[None]:
        receiver: RunLogReceiver | None = request.app.state.building_logs
        with use_run_logs(receiver) if receiver is not None else nullcontext():
            yield

    signed_in = [Depends(operator)]
    logged_action = [*signed_in, Depends(log_action)]
    async def open_smoke_observations(choice: SelectedDemo) -> SmokeObservationIntake:
        identity = uuid4().hex
        source = BuildingSource.model_validate(choice.scene.model_dump(exclude={"axes", "objects"}))
        from incident_platform.buildings.simulation import fire_smoke, zone_tracer
        from incident_platform.buildings.simulation.observations import now_utc
        from incident_platform.common.content_hash import hash_bytes
        run = BuildingRun(run_id=f"building_{identity}", source=source, source_id="illustrated_smoke_indicators",
            signal_map_checksum=hash_bytes(write_stable_json({"signal": "smoke_reported", "unit": "boolean",
                "rooms": sorted(space.entity_id for space in choice.design.spaces), "co_quantity": "carbon_monoxide", "co_unit": "ppm"})),
            model_checksum=hash_bytes(Path(fire_smoke.__file__).read_bytes() + Path(zone_tracer.__file__).read_bytes()), origin=now_utc().isoformat(),
            step_seconds=1, collect_every_seconds=1)
        intake = SmokeObservationIntake(store=queue_store, queue=analysis_queue if installation else None,
            run=run, incident_id=f"practice_{identity}",
            floors={space.entity_id: space.floor_id for space in choice.design.spaces},
            folder=settings.work_folder / "safety-observations" / run.run_id)
        await intake.start()
        marker = settings.work_folder / "runs" / f"{run.run_id}.json"
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_new_file(marker, write_stable_json({
            "run_id": run.run_id, "building_id": run.source.building_id,
            "building_hash": run.source.building_hash, "model_checksum": run.model_checksum,
            "signal_map_checksum": run.signal_map_checksum, "kind": "smoke_illustration",
            "scenario_id": "fire_smoke_illustration"}))
        return intake

    app.include_router(fire_router(catalog, settings.work_folder, open_smoke_observations), dependencies=logged_action)
    if operator_records is not None:
        check_private_review_location(operator_records, web)
        app.include_router(create_operator_router(operator_records, access_key,
                                                   authority=f"{HOST}:{port}", clients=settings.operator_clients))

    @app.get("/simulation/options", dependencies=signed_in)
    def options(request: Request) -> dict[str, object]:
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        return {"profiles": catalog.list_profiles(), "analysis_configurations": analysis.configurations,
                "fire_illustration_available": True, "automatic_analysis": installation is not None}

    @app.get("/simulation/run", dependencies=signed_in)
    async def run_status() -> dict[str, object]:
        return {**runner.view.model_dump(mode="json"), "watch_findings": runner.session.reports.watch_findings() if runner.session else [], "automatic_analysis": await analysis_queue.status(runner.view.run_id) if runner.view.run_id else {}}

    @app.post("/simulation/run", dependencies=logged_action)
    async def start(choice: RunChoice) -> DemoRunView:
        try:
            selected = await run_in_threadpool(
                catalog.select, choice.profile_id, choice.scenario_id, settings.work_folder / choice.profile_id,
            )
            if settings.benchmark is not None:
                def save_start(result: DemoRunView) -> None:
                    write_benchmark_record(settings.work_folder / "benchmark" / str(result.run_id) / "start.json",
                                           write_stable_json(result.model_dump(mode="json")))
                return await runner.start_prepared(selected, save_start=save_start)
            return await runner.start(selected)
        except DemoBusy as error:
            raise HTTPException(409, str(error)) from error
        except (OSError, ValueError) as error:
            raise HTTPException(422, "The selected building or scenario is not ready. Check the model files.") from error

    @app.post("/simulation/prepare", dependencies=logged_action)
    async def prepare(choice: RunChoice) -> DemoRunView:
        if settings.benchmark is None:
            raise HTTPException(409, "This run does not require preparation.")
        current_analysis = await analysis_queue.status(runner.view.run_id) if runner.view.run_id else {}
        if current_analysis.get("status") in ("queued", "running"):
            raise HTTPException(409, "Wait for the current analysis before preparing another run.")
        try:
            selected = await run_in_threadpool(
                catalog.select, choice.profile_id, choice.scenario_id, settings.work_folder / choice.profile_id,
            )
            return await runner.prepare(selected)
        except DemoBusy as error:
            raise HTTPException(409, str(error)) from error
        except (OSError, ValueError) as error:
            raise HTTPException(422, "The selected building preparation is unavailable.") from error

    @app.post("/simulation/stop", dependencies=logged_action)
    async def stop() -> DemoRunView:
        return await runner.stop()

    @app.post("/simulation/reports", status_code=201, dependencies=logged_action)
    async def send_report(
        report: OperatorReport,
        idempotency_key: Annotated[UUID4 | None, Header()] = None,
    ) -> DemoReportView:
        try:
            return await runner.save_operator_report(report, idempotency_key or uuid4())
        except DemoRunNotFound as error:
            raise HTTPException(404, str(error)) from error
        except ReportRoomNotFound as error:
            raise HTTPException(422, str(error)) from error
        except (DemoBusy, OperatorReportConflict) as error:
            raise HTTPException(409, str(error)) from error
        except (ReportDeliveryFailed, ReportDeliveryNotReady) as error:
            raise HTTPException(503, str(error)) from error

    def current_view() -> SimulationView:
        if runner.session is None:
            raise HTTPException(409, "Start a building run to see its readings.")
        return _read_view(runner.session)

    app.get("/simulation", dependencies=signed_in)(current_view)

    @app.get("/simulation/readings", dependencies=signed_in)
    def readings() -> ViewerReadings:
        return current_view().readings

    async def check_incident(request: Request, incident_id: str, *, include_archives: bool = False) -> None:
        if incident_id == runner.view.incident_id:
            return
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        try:
            saved_run = await analysis.read_building_run(incident_id)
            check_saved_run_scope(settings, saved_run, include_archives=include_archives)
            if saved_run.source.building_id not in {item["id"] for item in catalog.list_profiles()}:
                raise ValueError("The saved building is outside this catalog.")
        except (OSError, ValueError):
            raise HTTPException(404, "Choose a saved incident from this demo workspace.") from None

    @app.get("/simulation/incidents", dependencies=signed_in)
    async def recent_incidents(
        request: Request, limit: Annotated[int, Query(ge=1, le=SAVED_INCIDENT_PAGE_LIMIT)] = 20,
        offset: Annotated[int, Query(ge=0, le=SAVED_RUN_INDEX_LIMIT)] = 0,
        search: Annotated[str, Query(max_length=128)] = "",
        building_id: Annotated[str, Query(max_length=128)] = "", analysed_only: bool = False,
        run_id: Annotated[str, Query(max_length=128)] = "",
        incident_id: Annotated[str, Query(max_length=128)] = "",
    ) -> dict[str, object]:
        # The same workspace records and catalog guard the list and each detail.
        paths = tuple(islice((path for folder in dict.fromkeys((settings.work_folder, *settings.saved_work_folders))
                              for path in (folder / "runs").glob("*.json")), SAVED_RUN_INDEX_LIMIT + 1))
        if len(paths) > SAVED_RUN_INDEX_LIMIT:
            raise HTTPException(503, "The saved run index is too large to list.")
        try:
            allowed = tuple(dict.fromkeys(checked_id(path.stem) for path in paths))
        except ValueError:
            raise HTTPException(409, "The saved run index contains an invalid run ID.") from None
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        profiles = tuple(str(item["id"]) for item in catalog.list_profiles())
        if building_id:
            profiles = tuple(item for item in profiles if item == building_id)
        rows = await analysis.recent_incidents(
            allowed, profiles, limit=limit + 1, offset=offset, search=search.strip(),
            analysed_only=analysed_only, related_run_id=run_id, incident_id=incident_id)
        items = []
        for saved_incident_id, run, report_at, count in rows[:limit]:
            try:
                check_saved_run_scope(settings, run, include_archives=True)
            except (OSError, ValueError):
                raise HTTPException(409, "A saved run no longer matches this demo workspace.") from None
            items.append({"incident_id": saved_incident_id, "building_id": run.source.building_id,
                          "building_run_id": run.run_id, "latest_report_at": report_at,
                          "attempt_count": count})
        return {"items": items, "limit": limit, "offset": offset, "has_more": len(rows) > limit}

    @app.post("/simulation/analyze", dependencies=logged_action)
    async def analyze(request: Request, choice: AnalysisRequest) -> dict[str, object]:
        await check_incident(request, choice.incident_id)
        if analysis_lock.locked():
            raise HTTPException(409, "An analysis is already running.")
        async with analysis_lock:
            analysis: BuildingAnalysisService = request.app.state.building_analysis
            try:
                attempt = await analysis.analyze_current(choice.incident_id, choice.configuration, report_id=choice.report_id)
            except BuildingAnalysisError as error:
                content = {"message": str(error)}
                if error.execution_id is not None:
                    content["execution_id"] = error.execution_id
                raise HTTPException(409, detail=content) from error
            return {"status": attempt.status, "result": attempt.model_dump(mode="json")}

    @app.get("/simulation/reports/{incident_id}", dependencies=signed_in)
    async def saved_reports(request: Request, incident_id: StableId) -> dict[str, object]:
        await check_incident(request, incident_id, include_archives=True)
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        try:
            run = await analysis.read_building_run(incident_id)
            folder = check_saved_run_scope(settings, run, include_archives=True)
            selection = strict_json_loads(read_source_file(folder / "runs" / f"{run.run_id}.json"))
            if not isinstance(selection, dict) or not isinstance(selection.get("scenario_id"), str):
                raise TypeError("The saved run selection is invalid.")
            if selection.get("kind") == "smoke_illustration":
                choice = await run_in_threadpool(catalog.select_building, run.source.building_id,
                                                settings.work_folder / run.source.building_id)
                if selection.get("building_hash") != run.source.building_hash or choice.scene.building_hash != run.source.building_hash:
                    raise ValueError("The saved smoke observation does not match this building map.")
            else:
                choice = await run_in_threadpool(catalog.select, run.source.building_id, selection["scenario_id"],
                                                  settings.work_folder / run.source.building_id)
                if (choice.scene.building_hash, choice.provision.fmu_checksum, choice.signal_checksum) != (
                    run.source.building_hash, run.model_checksum, run.signal_map_checksum,
                ):
                    raise ValueError("The saved run does not match the current model and map.")
            reports = await analysis.saved_reports(incident_id)
            return {"scene": choice.scene.model_dump(mode="json"),
                    "run": DemoRunView(run_id=run.run_id, incident_id=incident_id,
                                       profile_id=run.source.building_id, reports=reports).model_dump(mode="json")}
        except (OSError, ValueError, TypeError) as error:
            raise HTTPException(409, "The saved reports or their model/map could not be verified.") from error

    @app.get("/simulation/analysis/{incident_id}", dependencies=signed_in)
    async def read_attempts(request: Request, incident_id: StableId) -> dict[str, object]:
        await check_incident(request, incident_id, include_archives=True)
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        try:
            attempts = await analysis.attempts(incident_id)
        except (BuildingAnalysisError, ValidationError) as error:
            raise HTTPException(409, SAVED_ANALYSIS_INVALID) from error
        return {"attempts": tuple(attempt.model_dump(mode="json") for attempt in attempts)}

    @app.get("/simulation/analysis/{incident_id}/{execution_id}", dependencies=signed_in)
    async def read_analysis(request: Request, incident_id: StableId, execution_id: StableId) -> dict[str, object]:
        await check_incident(request, incident_id, include_archives=True)
        analysis: BuildingAnalysisService = request.app.state.building_analysis
        try:
            attempt = await analysis.attempt(incident_id, execution_id)
        except BuildingAnalysisError as error:
            raise HTTPException(404, str(error)) from error
        except ValidationError as error:
            raise HTTPException(409, SAVED_ANALYSIS_INVALID) from error
        return attempt.model_dump(mode="json")

    app.mount("/", StaticFiles(directory=web, html=True))
    return app


def serve_demo(
    *, catalog_file: Path, work: Path, address: str, database_url: str, web: Path, port: int,
    collect_every_seconds: int, installation: BuildingAnalysisInstallation | None = None,
    benchmark_config: Path | None = None,
    bind_address: str = HOST, operator_client: str | None = None,
    simulator_host: str | None = None, operator_key_file: Path | None = None,
) -> None:
    if not 1 <= port <= 65535 or collect_every_seconds <= 0:
        raise ValueError("Set a valid operator port and a positive collection interval.")
    if not (web / "index.html").is_file():
        raise ValueError("Build the web viewer before starting the building demo.")
    if bind_address not in (HOST, "0.0.0.0") or (bind_address != HOST and not operator_client):
        raise ValueError("A container bind requires an explicit private operator ingress.")
    settings = DemoSettings(checked_simulator_url(address, simulator_host), database_url, work, collect_every_seconds,
                            benchmark=BenchmarkSetup(benchmark_config) if benchmark_config else None,
                            operator_clients=operator_clients(operator_client))
    access_key = existing_access_key(operator_key_file) if operator_key_file else token_urlsafe(32)
    catalog = load_demo_catalog(catalog_file)
    wait_for_simulation(settings.address, trusted_host=simulator_host)
    operator_records, operator_engine = configured_operator_records()
    app = create_demo_view(
        catalog, settings, web, port, access_key, installation=installation,
        operator_records=operator_records, operator_engine=operator_engine,
    )
    if operator_key_file:
        print(f"Operator viewer ready at http://{HOST}:{port}/", flush=True)
    else:
        print(f"Open the operator viewer at http://{HOST}:{port}/#simulation={access_key}", flush=True)
    uvicorn.run(app, host=bind_address, port=port, proxy_headers=False, access_log=False)
