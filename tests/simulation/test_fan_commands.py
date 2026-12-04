"""Check that operator commands keep one confirmed simulation time."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from incident_platform.buildings.design.modelica import generate_model
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.simulation.boptest import SimulationOutcomeUnknown
from incident_platform.buildings.simulation.collect_readings import (
    CollectionStatus,
    CollectReadings,
    ReadingsNotSaved,
)
from incident_platform.buildings.simulation.observations import BuildingRun
from incident_platform.buildings.simulation.operate_building import (
    FanCommand,
    FanUnavailable,
    OperateBuilding,
    SimulationMoved,
)
from incident_platform.buildings.simulation.signal_map import (
    AIRFLOW,
    FAN_HEALTH,
    SignalMap,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.persistence.building_observations import (
    BuildingObservationStore,
    BuildingSourceEnd,
)
from incident_platform.persistence.errors import PersistenceError
from pydantic import JsonValue
from sqlalchemy.exc import DBAPIError, IntegrityError

_DESIGN = Path(__file__).resolve().parents[2] / "simulation/one_room/building.json"


class CheckedSimulator:
    def __init__(self, signals: SignalMap) -> None:
        self.signals = signals
        self.fan = next(item for item in signals.inputs if item.quantity == FAN_HEALTH)
        self.commands: list[dict[str, JsonValue]] = []
        self.fail = False
        self.step_missing = False

    def _sample(self, time: int, setting: int, override: bool) -> dict[str, JsonValue]:
        return {
            "time": time, self.fan.point: setting, self.fan.activation_point: override,
            **{item.point: 0.5 * setting if item.quantity == AIRFLOW else 296.0
               for item in self.signals.measurements},
        }

    def initialize(self) -> dict[str, JsonValue]:
        return self._sample(0, 1, False)

    def step_seconds(self) -> float:
        if self.step_missing:
            raise httpx.ReadTimeout("The simulator stopped replying.")
        return 300

    def measurements(self) -> dict[str, JsonValue]:
        return {item.point: {"Unit": item.unit} for item in self.signals.measurements}

    def inputs(self) -> dict[str, JsonValue]:
        return {
            **{item.point: {"Unit": item.unit, "Minimum": item.min, "Maximum": item.max}
               for item in self.signals.inputs},
            **{item.activation_point: {"Unit": None} for item in self.signals.inputs},
        }

    def advance(self, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        self.commands.append(inputs)
        if self.fail:
            raise httpx.ReadTimeout("Simulation reply disappeared.")
        setting = inputs[self.fan.point]
        assert type(setting) is int
        return self._sample(300 * len(self.commands), setting, True)


@pytest.fixture
def operator() -> tuple[OperateBuilding, CheckedSimulator]:
    design = load_building_spec(_DESIGN.read_bytes())
    signals = SignalMap.model_validate(strict_json_loads(generate_model(design)["signal_map.json"]))
    simulator = CheckedSimulator(signals)
    return OperateBuilding(simulator, design, signals), simulator


def test_only_the_selected_fan_changes_and_a_repeat_keeps_time(
    operator: tuple[OperateBuilding, CheckedSimulator],
) -> None:
    service, simulator = operator
    with pytest.raises(FanUnavailable):
        service.set_fan("room_light", FanCommand(running=False, time_seconds=0))
    assert simulator.commands == []
    fan = simulator.fan
    off = service.set_fan(fan.entity_id, FanCommand(running=False, time_seconds=0))
    assert simulator.commands == [{fan.point: 0, fan.activation_point: True}]
    assert off.frame.time_seconds == 300 and off.previous_frame is not None
    assert off.previous_frame.time_seconds == 0
    assert not off.fans[0].running and off.fans[0].override_enabled
    with pytest.raises(SimulationMoved):
        service.set_fan(fan.entity_id, FanCommand(running=True, time_seconds=0))
    assert service.set_fan(fan.entity_id, FanCommand(running=False, time_seconds=300)) == off
    assert len(simulator.commands) == 1


def test_unconfirmed_step_blocks_further_commands(
    operator: tuple[OperateBuilding, CheckedSimulator],
) -> None:
    service, simulator = operator
    simulator.fail = True
    command = FanCommand(running=False, time_seconds=0)
    for _ in range(2):
        with pytest.raises(SimulationOutcomeUnknown):
            service.set_fan(simulator.fan.entity_id, command)
    last = service.readings()
    assert not last.confirmed and last.frame.time_seconds == 0
    assert last.fans[0].running and len(simulator.commands) == 1


def test_viewer_connection_check_keeps_time_and_stops_commands_when_the_session_is_lost(
    operator: tuple[OperateBuilding, CheckedSimulator],
) -> None:
    service, simulator = operator
    before = service.readings()
    assert service.check_connection()
    assert service.readings() == before
    assert simulator.commands == []

    simulator.step_missing = True
    assert not service.check_connection()
    assert service.readings() == before.model_copy(update={"confirmed": False})
    with pytest.raises(SimulationOutcomeUnknown):
        service.set_fan(simulator.fan.entity_id, FanCommand(running=False, time_seconds=0))
    assert simulator.commands == []


@pytest.mark.parametrize("temporary", [True, False], ids=["connection_lost", "constraint"])
async def test_fan_retries_the_same_reading_only_after_a_temporary_storage_error(
    operator: tuple[OperateBuilding, CheckedSimulator], temporary: bool,
) -> None:
    service, simulator = operator
    run = Mock(spec=BuildingRun, run_id="office_conditions", step_seconds=service.step_seconds)
    store = AsyncMock(spec=BuildingObservationStore)
    error = PersistenceError("WRITE_FAILED", "The database rejected the write.")
    error.__cause__ = (
        DBAPIError(None, None, ConnectionError(), connection_invalidated=True)
        if temporary else IntegrityError(None, None, ValueError("Check rejected the row."))
    )
    store.record.side_effect = (True, error, True)
    collector = CollectReadings(service, run, store)
    await collector.start()

    fan = simulator.fan.entity_id
    with pytest.raises(ReadingsNotSaved):
        await collector.set_fan(fan, FanCommand(running=False, time_seconds=0))
    assert len(simulator.commands) == 1
    assert store.record.await_count == 2

    if temporary:
        assert collector.status() == CollectionStatus.WAITING_FOR_STORAGE
        saved = await collector.set_fan(fan, FanCommand(running=False, time_seconds=300))
        assert saved.frame.time_seconds == 300
        assert store.record.await_count == 3
        assert store.record.await_args_list[-1] == store.record.await_args_list[-2]
        store.end.assert_not_awaited()
        assert collector.status() is None
    else:
        assert collector.status() == CollectionStatus.FAILED
        with pytest.raises(ReadingsNotSaved):
            await collector.set_fan(fan, FanCommand(running=True, time_seconds=300))
        assert store.record.await_count == 2
        store.end.assert_awaited_once()
        assert store.end.await_args.args[1] == BuildingSourceEnd.STORAGE_FAILED
    assert len(simulator.commands) == 1


@pytest.mark.parametrize("retry_storage", [False, True])
async def test_collection_deadlines_include_compute_time_and_keep_storage_retries(
    operator: tuple[OperateBuilding, CheckedSimulator], monkeypatch: pytest.MonkeyPatch,
    retry_storage: bool,
) -> None:
    from asyncio import Event

    from incident_platform.buildings.simulation import collect_readings

    service, simulator = operator
    clock = [0.0]
    advance_times: list[float] = []
    stop = Event()
    original_advance = simulator.advance

    def advance(inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        advance_times.append(clock[0])
        clock[0] += 30
        return original_advance({simulator.fan.point: 1, **inputs})

    async def wait_until(awaitable, *, timeout: float) -> None:
        awaitable.close()
        assert timeout >= 0
        clock[0] += timeout
        raise TimeoutError

    failed = False

    async def record(_run, batch) -> bool:
        nonlocal failed
        if retry_storage and batch.simulation_second == 300 and not failed:
            failed = True
            raise ConnectionError("Storage is temporarily unavailable.")
        if batch.simulation_second == 900:
            stop.set()
        return True

    monkeypatch.setattr(collect_readings, "monotonic", lambda: clock[0])
    monkeypatch.setattr(collect_readings, "wait_for", wait_until)
    monkeypatch.setattr(simulator, "advance", advance)
    run = Mock(spec=BuildingRun, run_id="paced_collection", step_seconds=300, collect_every_seconds=300)
    store = AsyncMock(spec=BuildingObservationStore)
    store.record.side_effect = record
    collector = CollectReadings(service, run, store)
    await collector.start()
    assert await collector.collect(stop) == BuildingSourceEnd.STOPPED
    assert advance_times == ([300, 630, 900] if retry_storage else [300, 600, 900])
    assert len(simulator.commands) == 3
    assert store.record.await_count == (5 if retry_storage else 4)
    store.end.assert_awaited_once()
