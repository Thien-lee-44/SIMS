"""Operational event scope, safe request labels and delivery failures."""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from json import loads
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from incident_platform import main
from incident_platform.persistence import log_store
from incident_platform.persistence.log_store import RunLogWriter, SavedLogFile, open_run_logs
from incident_platform.tracing.log_settings import LOG_DATABASE_URL_ENV, LOG_SCOPE_ENV
from incident_platform.tracing.run_logs import (
    LOG_ACCEPTED,
    LOG_CODE_CHECK_FAILED,
    LOG_CODE_TIMEOUT,
    LOG_EVENT_MODEL_DONE,
    LOG_EVENT_MODEL_TIMEOUT,
    LOG_EVENT_OUTPUT_REJECTED,
    LOG_EVENT_REQUEST_DONE,
    LOG_EVENT_RUN_FINISHED,
    LOG_EVENT_RUN_STARTED,
    LOG_FAILED,
    LOG_PROBLEM_BAD_EVENT,
    RunEvent,
    log_run,
    use_run_logs,
    write_run_log,
)


class MemoryLog:
    min_level = logging.DEBUG

    def __init__(self) -> None:
        self.events: list[RunEvent] = []

    def put(self, event: RunEvent) -> None:
        self.events.append(event)


def test_request_logs_use_registered_names_and_keep_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs = MemoryLog()

    @asynccontextmanager
    async def use_memory_log() -> AsyncIterator[MemoryLog]:
        yield logs

    monkeypatch.setenv(LOG_SCOPE_ENV, "test-scope")
    monkeypatch.setattr(log_store, "open_run_logs", use_memory_log)
    private = "test-credential-in-url"
    with TestClient(main.create_app()) as client:
        assert client.get("/health", headers={"Authorization": private}).json() == {"status": "ok"}
        assert client.get(f"/{private}?lookup={private}").status_code == 404
    assert [(event.route_name, event.http_status) for event in logs.events] == [
        ("health", 200), ("other", 404),
    ]
    assert all(private not in event.model_dump_json() for event in logs.events)


def test_apps_use_separate_request_log_receivers_and_close_them_once() -> None:
    first, second = MemoryLog(), MemoryLog()
    closed: list[MemoryLog] = []

    @asynccontextmanager
    async def open_logs(logs: MemoryLog) -> AsyncIterator[MemoryLog]:
        try:
            yield logs
        finally:
            closed.append(logs)

    with TestClient(main.create_app(open_logs=lambda: open_logs(first))) as first_client:
        with TestClient(main.create_app(open_logs=lambda: open_logs(second))) as second_client:
            assert first_client.get("/health").status_code == 200
            assert second_client.get("/missing").status_code == 404
        assert closed == [second]
        assert first_client.get("/health").status_code == 200

    assert closed == [second, first]
    assert [event.http_status for event in first.events] == [200, 200]
    assert [event.http_status for event in second.events] == [404]


class SaveLog:
    def __init__(self, *, fail: int = 0) -> None:
        self.fail = fail
        self.calls: list[list[RunEvent]] = []
        self.saved = asyncio.Event()

    async def save(self, events: Sequence[RunEvent]) -> None:
        self.calls.append(list(events))
        if len(self.calls) <= self.fail:
            raise RuntimeError("private model response")
        self.saved.set()


async def test_retry_keeps_event_id_and_warns_without_printing_error(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log_store, "_BATCH_WAIT", 0.01)
    store = SaveLog(fail=1)
    writer = RunLogWriter(store, logging.INFO, None)
    with use_run_logs(writer), log_run(run_id="run-a", incident_id="sample-a", trace_id="trace-a"):
        write_run_log(LOG_EVENT_MODEL_DONE)
        write_run_log(LOG_EVENT_RUN_FINISHED, result=LOG_ACCEPTED)
    try:
        await asyncio.wait_for(store.saved.wait(), timeout=2)
    finally:
        await writer.close()
    assert len(store.calls) == 2
    assert store.calls[0] == store.calls[1]
    assert store.calls[0][0].name == "run_finished"
    assert store.calls[0][0].run is not None
    assert store.calls[0][0].run.trace_id == "trace-a"
    assert "code=write_failed" in caplog.text
    assert "private model response" not in caplog.text



async def test_full_normal_queue_leaves_room_for_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log_store, "_NORMAL_LIMIT", 1)
    store = SaveLog()
    writer = RunLogWriter(store, logging.DEBUG, None)
    with use_run_logs(writer):
        write_run_log(LOG_EVENT_RUN_STARTED)
        write_run_log(LOG_EVENT_RUN_FINISHED)
        write_run_log(LOG_EVENT_MODEL_TIMEOUT, code=LOG_CODE_TIMEOUT, headers_seen=False)
    await writer.close()
    assert [[event.name for event in batch] for batch in store.calls] == [
        [LOG_EVENT_MODEL_TIMEOUT, LOG_EVENT_RUN_STARTED],
    ]
    assert "code=queue_full" in caplog.text


async def test_backup_batches_leave_a_turn_for_new_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(log_store, "_BATCH", 1)
    tmp_path.chmod(0o700)
    backup = SavedLogFile(tmp_path / "events", "test-scope")
    logs = MemoryLog()
    with use_run_logs(logs):
        write_run_log(LOG_EVENT_RUN_STARTED)
        write_run_log(LOG_EVENT_RUN_FINISHED)

    first_saved = asyncio.Event()
    continue_saving = asyncio.Event()

    class PausedStore(SaveLog):
        async def save(self, events: Sequence[RunEvent]) -> None:
            await super().save(events)
            if len(self.calls) == 1:
                first_saved.set()
                await continue_saving.wait()

    backup.open()
    try:
        backup.save(logs.events)
        store = PausedStore()
        writer = RunLogWriter(store, logging.INFO, backup)
        try:
            await asyncio.wait_for(first_saved.wait(), timeout=2)
            with use_run_logs(writer):
                write_run_log(LOG_EVENT_MODEL_TIMEOUT, code=LOG_CODE_TIMEOUT, headers_seen=False)
        finally:
            continue_saving.set()
            await writer.close()
        assert [batch[0].name for batch in store.calls] == [
            LOG_EVENT_RUN_STARTED, LOG_EVENT_MODEL_TIMEOUT, LOG_EVENT_RUN_FINISHED,
        ]
    finally:
        backup.close()


def test_log_checks_keep_valid_data_on_write_and_read(tmp_path: Path) -> None:
    tmp_path.chmod(0o700)
    backup = SavedLogFile(tmp_path / "events", "test-scope")
    logs = MemoryLog()
    with use_run_logs(logs), log_run(run_id="sample-run", incident_id="sample-case", trace_id="a" * 32):
        write_run_log(LOG_EVENT_OUTPUT_REJECTED, code=LOG_CODE_CHECK_FAILED, result=LOG_FAILED, duration_ms=4,
                      span_id="b" * 16)
    event, = logs.events
    database_event = RunEvent.from_database_row(event.database_row("test-scope"))
    backup.save([event])
    (backup_event,), _ = backup.read(0)
    assert database_event.to_log_json() == event.to_log_json() == backup_event.to_log_json()
    line = loads(event.to_log_json())
    assert line == {
        "event_id": str(event.event_id), "logged_at": event.model_dump(mode="json")["logged_at"],
        "duration_ms": 4, "service.name": "sims", "component": "validator",
        "operation": "check_output", "module": "output.source_output_checks", "stage": "validation",
        "severity_number": 13, "severity_text": "WARNING", "event_name": "output_rejected",
        "outcome": "failed", "error_code": "check_failed", "run_id": "sample-run",
        "incident_id": "sample-case", "sims_trace_id": "a" * 32, "sims_span_id": "b" * 16,
    }


def test_log_paths_reject_http_status_on_a_model_event(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    logs = MemoryLog()
    with use_run_logs(logs):
        write_run_log(LOG_EVENT_MODEL_DONE, http_status=200)
        write_run_log(LOG_EVENT_MODEL_DONE)
    valid_event, = logs.events
    assert f"code={LOG_PROBLEM_BAD_EVENT}" in caplog.text

    invalid_event = valid_event.model_copy(update={"http_status": 200})
    message = "log detail does not match its event"
    with pytest.raises(ValidationError, match=message):
        RunEvent.from_database_row(invalid_event.database_row("test-scope"))

    tmp_path.chmod(0o700)
    path = tmp_path / "events"
    path.touch(mode=0o600)
    path.write_bytes(b"test-scope\t" + invalid_event.model_dump_json().encode() + b"\n")
    backup = SavedLogFile(path, "test-scope")
    with pytest.raises(ValidationError, match=message):
        backup.read(0)


async def test_failed_writer_drops_held_events_on_close_and_reports_late_event(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_threads: set[int] = set()
    report = log_store.report_log_problem

    def record_thread(*args, **kwargs):
        report_threads.add(get_ident())
        report(*args, **kwargs)

    monkeypatch.setattr(log_store, "report_log_problem", record_thread)
    store = SaveLog(fail=5)
    writer = RunLogWriter(store, logging.INFO, None)
    with use_run_logs(writer):
        write_run_log(LOG_EVENT_RUN_STARTED)
        write_run_log(LOG_EVENT_OUTPUT_REJECTED, code=LOG_CODE_CHECK_FAILED)
        await writer.close()
        write_run_log(LOG_EVENT_RUN_FINISHED)
        await writer.close()
    assert len(store.calls) == 1
    assert writer._held() == 0
    assert "code=stop_incomplete held=0 dropped=2" in caplog.text
    assert "code=writer_unavailable held=0 dropped=1" in caplog.text
    assert "code=queue_full" not in caplog.text
    assert report_threads and get_ident() not in report_threads


@pytest.fixture
def log_lifetime(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    monkeypatch.setenv(LOG_DATABASE_URL_ENV, "postgresql+asyncpg://test:test@127.0.0.1/test")
    monkeypatch.setenv(LOG_SCOPE_ENV, "sample-site")
    monkeypatch.setenv("SIMS_LOG_BACKUP_FILE", "")
    monkeypatch.setenv("SIMS_LOG_SCHEMA", "public")
    monkeypatch.setenv("SIMS_LOG_LEVEL", "INFO")
    monkeypatch.setenv("SIMS_LOG_DETAIL_PERCENT", "100")
    disposed = asyncio.Event()

    async def dispose() -> None:
        disposed.set()

    monkeypatch.setattr(log_store, "create_async_engine", lambda *args, **kw: (
        SimpleNamespace(dispose=dispose)
    ))
    return disposed


def test_api_closes_log_engine_once_if_writer_start_fails(
    monkeypatch: pytest.MonkeyPatch, log_lifetime: asyncio.Event,
) -> None:
    steps: list[str] = []

    async def dispose() -> None:
        steps.append("closed")

    def open_engine(*_args: object, **_options: object) -> SimpleNamespace:
        steps.append("opened")
        return SimpleNamespace(dispose=dispose)

    def fail_start(*_args: object, **_options: object) -> None:
        raise RuntimeError("test writer setup failed")

    monkeypatch.setattr(log_store, "create_async_engine", open_engine)
    monkeypatch.setattr(log_store, "RunLogWriter", fail_start)
    with pytest.raises(RuntimeError, match="test writer setup failed"), TestClient(main.create_app()):
        pytest.fail("The app must stop when the writer cannot start")
    assert steps == ["opened", "closed"]


async def test_cancelled_start_releases_backup_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_lifetime: asyncio.Event,
) -> None:
    path = tmp_path / "logs"
    monkeypatch.setenv("SIMS_LOG_BACKUP_FILE", str(path))
    waiting, release, opened = Event(), Event(), Event()
    open_files: list[SavedLogFile] = []
    open_file = SavedLogFile.open

    def open_after_release(backup: SavedLogFile) -> None:
        open_files.append(backup)
        waiting.set()
        assert release.wait(timeout=2)
        open_file(backup)
        opened.set()

    monkeypatch.setattr(SavedLogFile, "open", open_after_release)

    async def serve() -> None:
        async with open_run_logs():
            pytest.fail("The cancelled writer must not start serving")

    start = asyncio.create_task(serve())
    try:
        assert await asyncio.to_thread(waiting.wait, 2)
        start.cancel()
        await asyncio.sleep(0)
        start.cancel()
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.to_thread(opened.wait, 2)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(start, timeout=2)
        replacement = SavedLogFile(path, "sample-site")
        try:
            open_file(replacement)
        finally:
            replacement.close()
        assert log_lifetime.is_set()
    finally:
        release.set()
        for log_file in open_files:
            log_file.close()


async def test_cancelled_stop_drains_writer_before_disposing_pool(
    monkeypatch: pytest.MonkeyPatch, log_lifetime: asyncio.Event,
) -> None:
    saving, finish_save, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()
    writers: list[RunLogWriter] = []

    class BusyStore:
        async def save(self, events: Sequence[RunEvent]) -> None:
            saving.set()
            await finish_save.wait()

    monkeypatch.setattr(log_store, "PostgresLogStore", lambda *args: BusyStore())
    close = RunLogWriter.close

    async def mark_close(writer: RunLogWriter) -> None:
        stopping.set()
        await close(writer)

    monkeypatch.setattr(RunLogWriter, "close", mark_close)

    async def serve() -> None:
        async with open_run_logs() as writer:
            assert writer is not None
            writers.append(writer)
            write_run_log(LOG_EVENT_REQUEST_DONE)
            await saving.wait()

    stop = asyncio.create_task(serve())
    try:
        await asyncio.wait_for(stopping.wait(), timeout=2)
        stop.cancel()
        await asyncio.sleep(0)
        stop.cancel()
        await asyncio.sleep(0)
        assert not log_lifetime.is_set()
        finish_save.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, timeout=2)
        assert log_lifetime.is_set()
        assert writers[0]._task.done() and writers[0]._held() == 0
    finally:
        finish_save.set()
        for writer in writers:
            await close(writer)


async def test_stopping_writer_keeps_file_locked_during_disk_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_lifetime: asyncio.Event,
) -> None:
    path = tmp_path / "logs"
    monkeypatch.setenv("SIMS_LOG_BACKUP_FILE", str(path))
    monkeypatch.setattr(log_store, "_STOP_WAIT", 0.01)
    reading, finish_read = Event(), Event()
    stop = asyncio.Event()
    read_file = SavedLogFile.read

    def wait_to_read(file: SavedLogFile, offset: int) -> tuple[list[RunEvent], int]:
        reading.set()
        assert finish_read.wait(timeout=2)
        return read_file(file, offset)

    monkeypatch.setattr(SavedLogFile, "read", wait_to_read)

    async def serve() -> None:
        async with open_run_logs():
            await stop.wait()

    service = asyncio.create_task(serve())
    replacement = SavedLogFile(path, "sample-site")
    try:
        assert await asyncio.to_thread(reading.wait, 2)
        stop.set()
        done, _ = await asyncio.wait({service}, timeout=0.1)
        assert not done and not log_lifetime.is_set()
        with pytest.raises(BlockingIOError):
            replacement.open()
        finish_read.set()
        await asyncio.wait_for(service, timeout=2)
        assert log_lifetime.is_set()
        replacement.open()
    finally:
        finish_read.set()
        stop.set()
        await service
        replacement.close()
