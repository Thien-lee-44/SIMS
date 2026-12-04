"""Real PostgreSQL checks of scoped access, retries and expired events."""

import asyncio
import logging
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from json import loads
from pathlib import Path
from uuid import uuid4

import pytest
from conftest import Database
from incident_platform.persistence import log_store
from incident_platform.persistence.log_store import (
    PostgresLogReader,
    PostgresLogStore,
    RunLogWriter,
    SavedLogFile,
)
from incident_platform.tracing.run_logs import (
    LOG_ACCEPTED,
    LOG_CODE_CHECK_FAILED,
    LOG_CODE_TIMEOUT,
    LOG_EVENT_ARCHIVE_SAVED,
    LOG_EVENT_GUIDANCE_FAILED,
    LOG_EVENT_MODEL_TIMEOUT,
    LOG_EVENT_OUTPUT_REJECTED,
    LOG_EVENT_RUN_FINISHED,
    LOG_EVENT_RUN_STARTED,
    LOG_FAILED,
    RunEvent,
    RunIds,
    log_run,
    use_run_logs,
    write_run_log,
)
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine


async def test_log_roles_keep_reads_and_writes_in_scope_and_drop_only_old_rows(
    database: Database, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    schema = database.schema
    suffix = uuid4().hex
    writer, reader, cleaner = (f"log_{label}_{suffix}" for label in ("write", "read", "clean"))
    password = uuid4().hex  # Disposable credentials for the three test logins.
    admin = create_async_engine(database.url, hide_parameters=True)
    url = make_url(database.url).set(password=password)
    write_engine = create_async_engine(url.set(username=writer), hide_parameters=True)
    read_engine = create_async_engine(url.set(username=reader), hide_parameters=True)
    clean_engine = create_async_engine(url.set(username=cleaner), hide_parameters=True)
    try:
        async with admin.begin() as connection:
            for role, access in ((writer, "write"), (reader, "read"), (cleaner, "clean")):
                await connection.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'"))
                await connection.execute(text(f"GRANT USAGE ON SCHEMA {schema} TO {role}"))
                await connection.execute(text(
                    f"GRANT EXECUTE ON FUNCTION {schema}.can_use_log_scope(text, text) TO {role}",
                ))
                await connection.execute(
                    text(f"INSERT INTO {schema}.app_log_scope_access VALUES (:role, 'site-one', :access)"),
                    {"role": role, "access": access},
                )
            await connection.execute(text(f"""
                GRANT INSERT (event_id, scope_id, logged_at, level, event_name, module_name,
                    stage, run_id, incident_id, trace_id, span_id, duration_ms, error_code,
                    reason_code, result, source_kind, route_choice, route_name, state_version,
                    http_status, provider_status, headers_seen, call_count, item_count)
                ON {schema}.app_logs TO {writer}
            """))
            await connection.execute(text(f"GRANT SELECT ON {schema}.app_logs TO {reader}"))
            await connection.execute(text(
                f"GRANT SELECT (event_id, scope_id, level, saved_at), DELETE "
                f"ON {schema}.app_logs TO {cleaner}",
            ))
            await connection.execute(text(f"""
                INSERT INTO {schema}.app_logs
                (event_id, scope_id, logged_at, level, event_name, module_name, stage)
                VALUES (gen_random_uuid(), 'site-two', now(), 40, 'run_failed', 'experiments.runs', 'run')
            """))

        store = PostgresLogStore(write_engine, "site-one", schema)
        event = RunEvent(name=LOG_EVENT_MODEL_TIMEOUT, code=LOG_CODE_TIMEOUT, headers_seen=False)
        await store.save([event])
        await store.save([event])
        archive = RunEvent(name=LOG_EVENT_ARCHIVE_SAVED)
        await store.save([archive])
        await store.save([RunEvent(
            name=LOG_EVENT_OUTPUT_REJECTED, code=LOG_CODE_CHECK_FAILED, result=LOG_FAILED, item_count=2,
            run=RunIds(run_id="review-run", incident_id="review-case", trace_id="a" * 32),
        )])
        with pytest.raises(PermissionError):
            await PostgresLogStore(admin, "site-one", schema).save([event])
        with pytest.raises(PermissionError):
            await PostgresLogStore(write_engine, "site-two", schema).save([event])
        async with write_engine.begin() as connection:
            with pytest.raises(DBAPIError):
                await connection.execute(text(f"""
                    INSERT INTO {schema}.app_logs
                    (event_id, scope_id, logged_at, level, event_name, module_name, stage)
                    VALUES (gen_random_uuid(), 'site-two', now(), 40, 'run_failed',
                            'experiments.runs', 'run')
                """))

        # A real missing writer service leaves redacted data for the next process.
        tmp_path.chmod(0o700)
        file = tmp_path / "events"
        backup = SavedLogFile(file, "site-one")
        backup.open()
        try:
            failed = RunLogWriter(PostgresLogStore(write_engine, "site-two", schema),
                                  logging.INFO, backup)
            with use_run_logs(failed), log_run(run_id="run-a", trace_id="trace-a", incident_id="case-a"):
                write_run_log(LOG_EVENT_RUN_FINISHED, result=LOG_ACCEPTED)
            await failed.close()
        finally:
            backup.close()
        assert file.stat().st_mode & 0o777 == 0o600
        assert "code=stop_incomplete held=1 dropped=0" in caplog.text
        since = datetime.now(UTC) - timedelta(hours=1)
        reader_store = PostgresLogReader(read_engine, "site-one", schema)
        await _check_recovery_sends_new_warnings(store, reader_store, file, since)
        saved, = await reader_store.read_json_lines(since=since, min_level=logging.DEBUG,
                                                     component="archive", operation="save_run")
        saved_fields = loads(saved)
        assert saved_fields["event_id"] == str(archive.event_id)
        assert saved_fields["module"] == "experiments.runs.batches"
        line, = await reader_store.read_json_lines(
            since=since, min_level=logging.WARNING, component="validator", operation="check_output",
            run_id="review-run", sims_trace_id="a" * 32, limit=1,
        )
        values = loads(line)
        assert values["sims_trace_id"] == "a" * 32
        assert "trace_id" not in values
        assert values["item_count"] == 2 and values["error_code"] == "check_failed"
        assert await reader_store.read_json_lines(since=since, component="validator", run_id="run-a") == ()
        with pytest.raises(PermissionError):
            await PostgresLogReader(read_engine, "site-two", schema).read_json_lines(since=since)
        with pytest.raises(PermissionError):
            await PostgresLogReader(write_engine, "site-one", schema).read_json_lines(since=since)
        with pytest.raises(PermissionError):
            await PostgresLogReader(admin, "site-one", schema).read_json_lines(since=since)

        export = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "incident_platform.persistence.log_store",
            "--component", "validator", "--level", "WARNING", "--limit", "1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ,
                 "SIMS_LOG_READ_DATABASE_URL": url.set(username=reader).render_as_string(hide_password=False),
                 "SIMS_LOG_SCOPE": "site-one", "SIMS_LOG_SCHEMA": schema},
        )
        stdout, stderr = await asyncio.wait_for(export.communicate(), timeout=10)
        assert export.returncode == 0 and not stderr
        assert loads(stdout) == values

        async with read_engine.begin() as connection:
            await connection.execute(text("SELECT set_config('app.scope', 'site-two', true)"))
            problems = (await connection.execute(text(f"""
                SELECT event_id, scope_id FROM {schema}.app_logs
                WHERE level >= 30 AND module_name = 'inference.port'
                ORDER BY logged_at DESC, event_id DESC
            """))).all()
            timeline = (await connection.execute(text(f"""
                SELECT event_name FROM {schema}.app_logs
                WHERE scope_id = 'site-one' AND run_id = 'run-a' AND trace_id = 'trace-a'
                ORDER BY logged_at DESC, event_id DESC
            """))).scalars().all()
            assert problems == [(event.event_id, "site-one")]
            assert timeline == ["run_finished"]
            assert await connection.scalar(text(
                f"SELECT count(*) FROM {schema}.app_logs WHERE scope_id = 'site-two'",
            )) == 0

        async with admin.begin() as connection:
            await connection.execute(text(
                f"UPDATE {schema}.app_logs SET saved_at = now() - interval '31 days' "
                "WHERE event_name IN ('model_timeout', 'run_failed')",
            ))
        async with clean_engine.begin() as connection:
            deleted = (await connection.execute(text(f"""
                DELETE FROM {schema}.app_logs
                WHERE event_id IN (SELECT event_id FROM {schema}.app_logs ORDER BY saved_at LIMIT 1000)
                RETURNING event_id
            """))).scalars().all()
            assert deleted == [event.event_id]

        async with admin.begin() as connection:
            # The stored stage can pass the database check even for the wrong event name.
            await connection.execute(text(f"""
                INSERT INTO {schema}.app_logs
                    (event_id, scope_id, logged_at, level, event_name, module_name, stage,
                     run_id, incident_id, trace_id, http_status)
                VALUES (gen_random_uuid(), 'site-one', now(), :level, :event_name, 'inference.port',
                        'request', 'bad-log-run', 'test-incident', 'test-trace', 200)
            """), {"event_name": LOG_EVENT_MODEL_TIMEOUT, "level": logging.WARNING})
        with pytest.raises(ValidationError, match="log detail does not match its event"):
            await reader_store.read_json_lines(since=since, run_id="bad-log-run")
    finally:
        await write_engine.dispose()
        await read_engine.dispose()
        await clean_engine.dispose()
        async with admin.begin() as connection:
            for role in (writer, reader, cleaner):
                # The test schema itself is removed by the shared test setup.
                exists = await connection.scalar(
                    text("SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :role)"),
                    {"role": role},
                )
                if exists:
                    await connection.execute(text(f"DROP OWNED BY {role}"))
                    await connection.execute(text(f"DROP ROLE {role}"))
        await admin.dispose()


async def _check_recovery_sends_new_warnings(
    store: PostgresLogStore, reader: PostgresLogReader, path: Path, since: datetime,
) -> None:
    size = log_store._BATCH
    old = [RunEvent(name=LOG_EVENT_RUN_STARTED) for _ in range(2 * size)]
    warning = RunEvent(name=LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_TIMEOUT)
    new = [RunEvent(name=LOG_EVENT_RUN_FINISHED) for _ in range(size)]
    await store.save(old[:1])  # The retry must keep the same database row ID.
    first_sent, send_more = asyncio.Event(), asyncio.Event()
    calls: list[list[RunEvent]] = []

    class WatchedStore:
        async def save(self, events: Sequence[RunEvent]) -> None:
            await store.save(events)
            calls.append(list(events))
            if len(calls) == 1:
                first_sent.set()
                await send_more.wait()

    backup = SavedLogFile(path, "site-one")
    backup.open()
    try:
        assert backup.save(old) == 0
        writer = RunLogWriter(WatchedStore(), logging.INFO, backup)
        try:
            await asyncio.wait_for(first_sent.wait(), timeout=5)
            for event in new:
                writer.put(event)
            writer.put(warning)
        finally:
            send_more.set()
            await writer.close()
    finally:
        backup.close()

    assert calls[1] == [warning, *new[:-1]]
    assert [event.event_id for event in calls[2]] == [event.event_id for event in old[size - 1:2 * size - 1]]
    assert calls[3] == new[-1:]
    assert len(calls) == 5
    assert not path.exists() and not path.with_name(path.name + ".sending").exists()
    lines = await reader.read_json_lines(since=since, component="runner", limit=len(old) + len(new) + 2)
    assert sum(loads(line)["event_name"] == "run_started" for line in lines) == len(old)
    line, = await reader.read_json_lines(since=since, component="guidance", min_level=logging.WARNING)
    assert loads(line)["event_id"] == str(warning.event_id)
