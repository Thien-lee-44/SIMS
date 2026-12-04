"""Save confirmed replies from the simulation used by the viewer."""

from asyncio import Event, Lock, wait_for
from collections.abc import Awaitable, Callable
from enum import StrEnum
from time import monotonic

from pydantic import JsonValue
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.concurrency import run_in_threadpool

from incident_platform.buildings.simulation.boptest import SimulationOutcomeUnknown
from incident_platform.buildings.simulation.observations import (
    BuildingRun,
    ObservationBatch,
    now_utc,
)
from incident_platform.buildings.simulation.operate_building import (
    FanCommand,
    OperateBuilding,
    SimulationMoved,
    SimulationReadings,
)
from incident_platform.buildings.simulation.recording import RunSchedule, schedule_inputs
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.persistence.building_observations import (
    BuildingObservationStore,
    BuildingSourceEnd,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.tracing.run_logs import (
    LOG_CODE_STORAGE_FAILED,
    LOG_EVENT_BUILDING_COLLECTION_RESUMED,
    LOG_EVENT_BUILDING_CONNECTION_LOST,
    LOG_EVENT_BUILDING_READINGS_SAVED,
    LOG_EVENT_BUILDING_REPORT_FAILED,
    LOG_EVENT_BUILDING_SIMULATION_FAILED,
    LOG_EVENT_BUILDING_WAITING_FOR_REPORT,
    LOG_EVENT_BUILDING_WAITING_FOR_STORAGE,
    LOG_EVENT_STORAGE_FAILED,
    LOG_FAILED,
    EventName,
    write_run_log,
)

_RETRYABLE_DATABASE_STATES = frozenset(("40001", "40P01", "57P01", "57P02", "57P03"))
_END_EVENTS: dict[BuildingSourceEnd, EventName] = {
    BuildingSourceEnd.DISCONNECTED: LOG_EVENT_BUILDING_CONNECTION_LOST,
    BuildingSourceEnd.SIMULATION_FAILED: LOG_EVENT_BUILDING_SIMULATION_FAILED,
    BuildingSourceEnd.REPORT_FAILED: LOG_EVENT_BUILDING_REPORT_FAILED,
}


class CollectionStatus(StrEnum):
    WAITING_FOR_STORAGE = "waiting_for_storage"
    WAITING_FOR_REPORT = "waiting_for_report"
    COMPLETED = "completed"
    FAILED = "failed"


_WAIT_EVENTS: dict[CollectionStatus, EventName] = {
    CollectionStatus.WAITING_FOR_STORAGE: LOG_EVENT_BUILDING_WAITING_FOR_STORAGE,
    CollectionStatus.WAITING_FOR_REPORT: LOG_EVENT_BUILDING_WAITING_FOR_REPORT,
}


class ReadingsNotSaved(ValueError):
    """Storage has not confirmed the simulation readings."""


class ScheduleControlsActive(ValueError):
    """Manual fan controls cannot change a run with scheduled controls."""


class ReportDeliveryNotReady(ValueError):
    """A report could not be saved yet and should be retried."""


class ReportDeliveryFailed(ValueError):
    """A report cannot be saved for this run."""


def temporary_storage_error(error: BaseException) -> bool:
    if isinstance(error, DBAPIError):
        state = getattr(error.orig, "sqlstate", "") or ""
        return error.connection_invalidated or state.startswith("08") or state in _RETRYABLE_DATABASE_STATES
    if isinstance(error, (ConnectionError, TimeoutError, PoolTimeout)):
        return True
    return error.__cause__ is not None and temporary_storage_error(error.__cause__)


class CollectReadings:
    def __init__(
        self, simulation: OperateBuilding, run: BuildingRun, store: BuildingObservationStore, *,
        schedule: RunSchedule | None = None,
        signals: SignalMap | None = None,
        on_saved_reading: Callable[[ObservationBatch, int], Awaitable[None]] | None = None,
        on_step_completed: Callable[[int, str, str, float], None] | None = None,
        controls_at_tick: Callable[[int], dict[str, JsonValue]] | None = None,
    ) -> None:
        if run.step_seconds != simulation.step_seconds:
            raise ValueError("The run and simulation must use the same step.")
        if schedule is not None and (signals is None or schedule.step_seconds != run.step_seconds):
            raise ValueError("A schedule needs the matching signal map and simulation step.")
        self._simulation = simulation
        self._run = run
        self._store = store
        self._schedule = schedule
        self._controls = (
            schedule_inputs(schedule, signals) if schedule is not None and signals is not None else {}
        )
        self._on_saved_reading = on_saved_reading
        self._on_step_completed = on_step_completed
        if controls_at_tick is not None and (schedule is None or schedule.controls):
            raise ValueError("Online controls need a duration-only collection schedule.")
        self._controls_at_tick = controls_at_tick
        self._writer = Lock()
        self._end_writer = Lock()
        self._end_saved = False
        self._saved_second: int | None = None
        self._reported_second: int | None = None
        self._status: CollectionStatus | None = None
        self._failure_reason: BuildingSourceEnd | None = None

    async def start(self) -> None:
        await self._store.start(self._run)
        try:
            await self._save_for_operator()
        except ReadingsNotSaved:
            # The viewer reports the error. Collection handles the next attempt.
            return

    def status(self) -> CollectionStatus | None:
        return self._status

    async def _save_reply(self) -> None:
        batch = await run_in_threadpool(self._simulation.observation_batch)
        if batch.simulation_second != self._saved_second:
            if await self._store.record(self._run, batch):
                write_run_log(LOG_EVENT_BUILDING_READINGS_SAVED, item_count=len(batch.readings))
            self._saved_second = batch.simulation_second
        if batch.simulation_second != self._reported_second:
            if self._on_saved_reading is not None:
                await self._on_saved_reading(
                    batch, batch.simulation_second + self._run.step_seconds,
                )
            self._reported_second = batch.simulation_second

    async def _end(self, reason: BuildingSourceEnd) -> bool:
        async with self._end_writer:
            if self._end_saved:
                return True
            try:
                await self._store.end(self._run.run_id, reason, now_utc())
            except (PersistenceError, OSError, SQLAlchemyError):
                write_run_log(
                    LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_FAILED,
                )
                return False
            self._end_saved = True
            if (event := _END_EVENTS.get(reason)) is not None:
                write_run_log(event, result=LOG_FAILED)
            return True

    def _set_wait(self, status: CollectionStatus) -> None:
        if self._status != status:
            self._status = status
            write_run_log(_WAIT_EVENTS[status])

    async def _save_for_operator(self) -> None:
        if self._status == CollectionStatus.FAILED:
            raise ReadingsNotSaved("The viewer could not save the simulation readings.")
        try:
            await self._save_reply()
        except ReportDeliveryNotReady as error:
            self._set_wait(CollectionStatus.WAITING_FOR_REPORT)
            raise ReadingsNotSaved("The viewer is waiting to save a report.") from error
        except ReportDeliveryFailed as error:
            self._status = CollectionStatus.FAILED
            self._failure_reason = BuildingSourceEnd.REPORT_FAILED
            await self._end(self._failure_reason)
            raise ReadingsNotSaved("The viewer could not save a report.") from error
        except (PersistenceError, OSError, SQLAlchemyError) as error:
            if temporary_storage_error(error):
                self._set_wait(CollectionStatus.WAITING_FOR_STORAGE)
                raise ReadingsNotSaved("The viewer is waiting to save the simulation readings.") from error
            self._status = CollectionStatus.FAILED
            self._failure_reason = BuildingSourceEnd.STORAGE_FAILED
            write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_FAILED)
            await self._end(self._failure_reason)
            raise ReadingsNotSaved("The viewer could not save the simulation readings.") from error
        if self._status in _WAIT_EVENTS:
            write_run_log(LOG_EVENT_BUILDING_COLLECTION_RESUMED)
        self._status = None

    async def set_fan(self, entity_id: str, command: FanCommand) -> SimulationReadings:
        if self._schedule is not None:
            raise ScheduleControlsActive("Stop the scheduled run before changing the fan.")
        async with self._writer:
            await self._save_for_operator()
            try:
                reply = await run_in_threadpool(self._simulation.set_fan, entity_id, command)
            except SimulationOutcomeUnknown:
                await self._end(BuildingSourceEnd.DISCONNECTED)
                raise
            await self._save_for_operator()
            return reply

    async def collect(self, stop: Event) -> BuildingSourceEnd:
        reason = BuildingSourceEnd.STOPPED
        try:
            reason = await self._collect_steps(stop)
        finally:
            saved = await self._end(self._failure_reason or reason)
        if not saved:
            self._status = CollectionStatus.FAILED
            return BuildingSourceEnd.STORAGE_FAILED
        if reason == BuildingSourceEnd.COMPLETED:
            self._status = CollectionStatus.COMPLETED
        return reason

    async def _collect_steps(self, stop: Event) -> BuildingSourceEnd:
        interval = self._run.collect_every_seconds
        started = monotonic()
        next_deadline = started + interval
        retry_after = next_deadline
        while not stop.is_set():
            if self._status == CollectionStatus.FAILED:
                return self._failure_reason or BuildingSourceEnd.STORAGE_FAILED
            if (
                self._schedule is not None
                and self._saved_second == self._reported_second == self._schedule.duration_seconds
            ):
                return BuildingSourceEnd.COMPLETED
            try:
                await wait_for(stop.wait(), timeout=max(0, max(next_deadline, retry_after) - monotonic()))
            except TimeoutError:
                async with self._writer:
                    if stop.is_set():
                        break
                    try:
                        await self._save_for_operator()
                        if stop.is_set():
                            break
                        if self._schedule is not None:
                            start_second = self._saved_second
                            if start_second is None:
                                raise ReadingsNotSaved("Save the first readings before advancing.")
                            if start_second == self._schedule.duration_seconds:
                                return BuildingSourceEnd.COMPLETED
                            command_started_at = now_utc().isoformat()
                            await run_in_threadpool(
                                self._simulation.advance_with_controls,
                                self._controls_at_tick(start_second) if self._controls_at_tick else self._controls.get(start_second, {}), start_second,
                            )
                            if self._on_step_completed is not None:
                                self._on_step_completed(start_second, command_started_at,
                                    self._simulation.observation_batch().received_at, monotonic() - started)
                        else:
                            await run_in_threadpool(self._simulation.advance_readings)
                        # Keep computation and storage time inside the collection interval.
                        next_deadline += interval
                        await self._save_for_operator()
                        retry_after = next_deadline
                    except (SimulationOutcomeUnknown, SimulationMoved):
                        return BuildingSourceEnd.DISCONNECTED
                    except ReadingsNotSaved:
                        if self.status() == CollectionStatus.FAILED:
                            return self._failure_reason or BuildingSourceEnd.STORAGE_FAILED
                        # Retry storage without a busy loop or a second advance of the same step.
                        retry_after = monotonic() + interval
                    except (OSError, TypeError, ValueError, RuntimeError):
                        self._status = CollectionStatus.FAILED
                        return BuildingSourceEnd.SIMULATION_FAILED
        return BuildingSourceEnd.STOPPED
