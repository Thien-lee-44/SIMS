"""Prepared workers remain connected without advancing the simulation."""

from asyncio import Event
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

from incident_platform.buildings.simulation import demo_run
from incident_platform.buildings.simulation.demo_run import (
    DemoBusy,
    DemoRun,
    DemoRunView,
    DemoStatus,
)


@pytest.mark.asyncio
async def test_ready_wait_checks_connection_without_advancing_and_rechecks_at_start(monkeypatch):
    simulation = SimpleNamespace(check_connection=Mock(return_value=True), advance_readings=Mock())
    session = SimpleNamespace(simulation=simulation)
    choice = SimpleNamespace(profile=SimpleNamespace(id="building"), scenario=SimpleNamespace(id="scenario"))

    @asynccontextmanager
    async def opened(*args):
        yield session

    collect = AsyncMock(return_value=DemoStatus.COMPLETED)
    runner = DemoRun(opened, collect)
    runner._view = DemoRunView(profile_id="building", scenario_id="scenario")
    waits = 0

    async def wait(awaitable, *, timeout):
        nonlocal waits
        assert timeout == demo_run.CONNECTION_CHECK_SECONDS
        waits += 1
        if waits == 1:
            awaitable.close()
            raise TimeoutError
        assert runner.view.status == DemoStatus.READY
        assert runner.view.started_at is None
        collect.assert_not_awaited()
        await runner.start_prepared(choice)
        await awaitable

    monkeypatch.setattr(demo_run, "wait_for", wait)
    await runner._prepare_and_watch(choice, "building_run", Event())
    assert simulation.check_connection.call_count == 2
    simulation.advance_readings.assert_not_called()
    collect.assert_awaited_once_with(session, ANY)
    assert runner.view.status == DemoStatus.COMPLETED
    assert runner.view.started_at is not None


@pytest.mark.asyncio
async def test_disconnected_ready_worker_fails_without_starting_collection(monkeypatch):
    simulation = SimpleNamespace(check_connection=Mock(return_value=False))
    session = SimpleNamespace(simulation=simulation)

    @asynccontextmanager
    async def opened(*args):
        yield session

    async def wait(awaitable, *, timeout):
        awaitable.close()
        raise TimeoutError

    collect = AsyncMock()
    runner = DemoRun(opened, collect)
    monkeypatch.setattr(demo_run, "wait_for", wait)
    await runner._prepare_and_watch(None, "building_run", Event())
    assert runner.view.status == DemoStatus.FAILED
    assert runner.view.started_at is None
    collect.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_rejects_expired_preparation_before_writing_start():
    choice = SimpleNamespace(profile=SimpleNamespace(id="building"), scenario=SimpleNamespace(id="scenario"))
    runner = DemoRun(Mock(), AsyncMock())
    runner._view = DemoRunView(profile_id="building", scenario_id="scenario", status=DemoStatus.READY)
    runner.session = SimpleNamespace(simulation=SimpleNamespace(check_connection=Mock(return_value=False)))
    save_start = Mock()
    with pytest.raises(DemoBusy, match="Prepare it again"):
        await runner.start_prepared(choice, save_start=save_start)
    save_start.assert_not_called()
    assert runner.view.status == DemoStatus.FAILED
    assert runner.view.started_at is None


@pytest.mark.asyncio
async def test_benchmark_collection_uses_selected_step_instead_of_global_interval(monkeypatch):
    from incident_platform.buildings.simulation import demo_view

    settings = SimpleNamespace(collect_every_seconds=10)
    choice = SimpleNamespace(schedule=SimpleNamespace(step_seconds=5))
    captured = {}

    async def save_settings(actual, selected, run_id):
        captured["saved_interval"] = actual.collect_every_seconds
        raise RuntimeError("settings captured before opening external services")

    monkeypatch.setattr(demo_view, "_save_run_settings", Mock())
    async def threaded(fn, actual, selected, run_id):
        return await save_settings(actual, selected, run_id)
    monkeypatch.setattr(demo_view, "run_in_threadpool", threaded)
    monkeypatch.setattr(demo_view, "replace", lambda value, **changes: SimpleNamespace(**(vars(value) | changes)))
    with pytest.raises(RuntimeError, match="settings captured"):
        async with demo_view.open_demo_session(settings, choice, "run", Mock(), benchmark=object()):
            pass
    assert captured["saved_interval"] == 5
