"""Keep the selected building session and its status for the operator."""

from asyncio import Event, Lock, Task, create_task, wait_for
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager, nullcontext
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID, uuid4

import httpx
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingScene
from incident_platform.buildings.reports.demo_reports import (
    DemoReports,
    DemoReportView,
    OperatorReport,
    building_incident_id,
)
from incident_platform.buildings.simulation.demo_catalog import SelectedDemo
from incident_platform.buildings.simulation.observations import now_utc
from incident_platform.buildings.simulation.operate_building import OperateBuilding
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.buildings.simulation.simulation_view import (
    CONNECTION_CHECK_SECONDS,
    ObservedBuilding,
)
from incident_platform.contracts.fields import StableId
from incident_platform.tracing.run_logs import (
    LOG_CODE_RUN_FAILED,
    LOG_EVENT_BUILDING_COMPLETED,
    LOG_EVENT_BUILDING_FAILED,
    LOG_EVENT_BUILDING_REPORT_SAVED,
    LOG_EVENT_BUILDING_RUNNING,
    LOG_EVENT_BUILDING_STARTING,
    LOG_EVENT_BUILDING_STOPPED,
    LOG_EVENT_BUILDING_STOPPING,
    LOG_FAILED,
    EventName,
    log_run,
    write_run_log,
)


class DemoStatus(StrEnum):
    IDLE = "idle"
    PREPARING = "preparing"
    READY = "ready"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


_STATUS_EVENTS: dict[DemoStatus, EventName] = {
    DemoStatus.STARTING: LOG_EVENT_BUILDING_STARTING,
    DemoStatus.RUNNING: LOG_EVENT_BUILDING_RUNNING,
    DemoStatus.STOPPING: LOG_EVENT_BUILDING_STOPPING,
    DemoStatus.STOPPED: LOG_EVENT_BUILDING_STOPPED,
    DemoStatus.COMPLETED: LOG_EVENT_BUILDING_COMPLETED,
    DemoStatus.FAILED: LOG_EVENT_BUILDING_FAILED,
}


class DemoRunView(DesignRecord):
    run_id: StableId | None = None
    profile_id: StableId | None = None
    scenario_id: StableId | None = None
    status: DemoStatus = DemoStatus.IDLE
    incident_id: StableId | None = None
    incident_ids: tuple[StableId, ...] = ()
    message: str | None = None
    reports: tuple[DemoReportView, ...] = ()
    prepared_at: str | None = None
    started_at: str | None = None


class DemoBusy(ValueError):
    pass


class DemoRunNotFound(ValueError):
    pass


class ReportRoomNotFound(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class DemoSession:
    scene: BuildingScene
    signals: SignalMap
    simulation: OperateBuilding
    observed: ObservedBuilding
    reports: DemoReports


OpenSession = Callable[
    [SelectedDemo, str, Callable[[str, DemoReportView], None]], AbstractAsyncContextManager[DemoSession]
]


class DemoRun:
    """Open one simulator at a time and keep its last readings after it closes."""

    def __init__(
        self,
        open_session: OpenSession,
        run_session: Callable[[DemoSession, Event], Awaitable[DemoStatus]],
    ) -> None:
        self._open_session = open_session
        self._run_session = run_session
        self._guard = Lock()
        self._start = Event()
        self._stop = Event()
        self._task: Task[None] | None = None
        self._view = DemoRunView()
        self._trace_id: str | None = None
        self.session: DemoSession | None = None

    @property
    def view(self) -> DemoRunView:
        return self._view

    def _set_status(self, status: DemoStatus, message: str | None = None) -> None:
        before = self._view.status
        self._view = self._view.model_copy(update={"status": status, "message": message})
        event = _STATUS_EVENTS.get(status)
        if before != status and event is not None:
            with self._log_scope():
                if status == DemoStatus.FAILED:
                    write_run_log(event, code=LOG_CODE_RUN_FAILED, result=LOG_FAILED)
                else:
                    write_run_log(event)

    def _log_scope(self) -> AbstractContextManager[None]:
        run_id, trace_id = self._view.run_id, self._trace_id
        if run_id is None or trace_id is None:
            return nullcontext()
        return log_run(run_id=run_id, incident_id=self._view.incident_id or building_incident_id(run_id), trace_id=trace_id)

    def _save_report(self, incident_id: str, report: DemoReportView) -> None:
        current_reports = self._view.reports if self._view.incident_id == incident_id else ()
        if not any(previous.id == report.id for previous in current_reports):
            self._view = self._view.model_copy(update={
                "incident_id": incident_id, "reports": (*current_reports, report),
                "incident_ids": tuple(dict.fromkeys((*self._view.incident_ids, incident_id))),
            })
            with self._log_scope():
                write_run_log(LOG_EVENT_BUILDING_REPORT_SAVED, item_count=len(self._view.reports))

    async def prepare(self, choice: SelectedDemo) -> DemoRunView:
        async with self._guard:
            if self._task is not None and not self._task.done():
                raise DemoBusy("Stop the current preparation or run first.")
            self._stop = stop = Event()
            self._start = Event()
            self.session = None
            run_id = f"building_{uuid4().hex}"
            self._trace_id = f"simulation_trace_{uuid4().hex}"
            self._view = DemoRunView(run_id=run_id, profile_id=choice.profile.id,
                                     scenario_id=choice.scenario.id, status=DemoStatus.PREPARING)
            self._task = create_task(self._prepare_and_watch(choice, run_id, stop))
            return self._view

    async def start_prepared(self, choice: SelectedDemo, *,
                             save_start: Callable[[DemoRunView], None] | None = None) -> DemoRunView:
        async with self._guard:
            if (self._view.status != DemoStatus.READY or choice.profile.id != self._view.profile_id
                or choice.scenario.id != self._view.scenario_id):
                raise DemoBusy("Prepare the selected building before starting it.")
            if self.session is None or not await run_in_threadpool(self.session.simulation.check_connection):
                self._stop.set()
                self._start.set()
                self._set_status(DemoStatus.FAILED, "The prepared simulation disconnected. Prepare it again.")
                raise DemoBusy("The prepared simulation disconnected. Prepare it again.")
            started = self._view.model_copy(update={"started_at": now_utc().isoformat()})
            if save_start is not None:
                save_start(started.model_copy(update={"status": DemoStatus.RUNNING}))
            self._view = started
            self._set_status(DemoStatus.RUNNING)
            self._start.set()
            return self._view

    async def _prepare_and_watch(self, choice: SelectedDemo, run_id: str, stop: Event) -> None:
        with self._log_scope():
            try:
                async with self._open_session(choice, run_id, self._save_report) as session:
                    self.session = session
                    if stop.is_set():
                        self._set_status(DemoStatus.STOPPED)
                        return
                    self._view = self._view.model_copy(update={"prepared_at": now_utc().isoformat()})
                    self._set_status(DemoStatus.READY)
                    while not self._start.is_set():
                        try:
                            await wait_for(self._start.wait(), timeout=CONNECTION_CHECK_SECONDS)
                        except TimeoutError:
                            # Keep the prepared worker alive without advancing physical time.
                            if not await run_in_threadpool(session.simulation.check_connection):
                                self._set_status(DemoStatus.FAILED, "The prepared simulation disconnected. Prepare it again.")
                                return
                    if self._view.status == DemoStatus.FAILED:
                        return
                    status = DemoStatus.STOPPED if stop.is_set() else await self._run_session(session, stop)
                    self._set_status(status)
            except (OSError, ValueError, TypeError, RuntimeError, httpx.HTTPError, SQLAlchemyError):
                self._set_status(DemoStatus.FAILED, "The building preparation or run could not continue. Check the service logs.")

    async def start(self, choice: SelectedDemo) -> DemoRunView:
        async with self._guard:
            if self._task is not None and not self._task.done():
                raise DemoBusy("Stop the current building run before starting another one.")
            self._stop = stop = Event()
            self.session = None
            run_id = f"building_{uuid4().hex}"
            self._trace_id = f"simulation_trace_{uuid4().hex}"
            self._view = DemoRunView(run_id=run_id, profile_id=choice.profile.id, scenario_id=choice.scenario.id)
            self._set_status(DemoStatus.STARTING)
            self._task = create_task(self._watch(choice, run_id, stop))
            return self._view

    async def stop(self, *, wait: bool = False) -> DemoRunView:
        async with self._guard:
            task = self._task
            if task is not None and not task.done():
                self._stop.set()
                self._start.set()
                if self._view.status in (DemoStatus.PREPARING, DemoStatus.READY, DemoStatus.STARTING, DemoStatus.RUNNING):
                    self._set_status(DemoStatus.STOPPING)
        if wait and task is not None:
            await task
        return self._view

    async def save_operator_report(self, report: OperatorReport, request_id: UUID) -> DemoReportView:
        async with self._guard:
            if report.run_id != self._view.run_id:
                raise DemoRunNotFound("Choose the current building run.")
            session = self.session
            if session is None or self._view.status != DemoStatus.RUNNING:
                raise DemoBusy("Wait for the building run to start before sending a report.")
            if not any(
                item.entity_id == report.room_id and item.floor_id == report.floor_id
                and item.object_kind == "room" for item in session.scene.objects
            ):
                raise ReportRoomNotFound("Choose a room on the selected floor.")
            simulation_second = session.reports.last_saved_second
            if simulation_second is None:
                raise DemoBusy("Wait for the building to confirm its readings before sending a report.")
            return await session.reports.save_operator_report(report, simulation_second, request_id)

    async def _watch(self, choice: SelectedDemo, run_id: str, stop: Event) -> None:
        with self._log_scope():
            await self._open_and_watch(choice, run_id, stop)

    async def _open_and_watch(self, choice: SelectedDemo, run_id: str, stop: Event) -> None:
        try:
            if stop.is_set():
                self._set_status(DemoStatus.STOPPED)
                return
            status = DemoStatus.STOPPED
            async with self._open_session(choice, run_id, self._save_report) as session:
                self.session = session
                if not stop.is_set():
                    self._set_status(DemoStatus.RUNNING)
                    try:
                        status = await self._run_session(session, stop)
                    finally:
                        # Finish any report already saving before the session closes its intake.
                        async with self._guard:
                            self._set_status(DemoStatus.STOPPING)
            message = "The building run stopped before all readings were saved." if status == DemoStatus.FAILED else None
            self._set_status(status, message)
        except (OSError, ValueError, TypeError, RuntimeError, httpx.HTTPError, SQLAlchemyError):
            self._set_status(DemoStatus.FAILED, "The building run could not continue. Check the service logs.")
