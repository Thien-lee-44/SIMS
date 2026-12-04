"""Write sets of allowed log events to PostgreSQL within size and time limits."""

import asyncio
import logging
import os
import re
import stat
from argparse import ArgumentParser, Namespace
from collections import deque
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol, cast

from sqlalchemy import text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from incident_platform.common.content_hash import saved_content_hasher
from incident_platform.common.environment import read_environment
from incident_platform.tracing.log_settings import (
    LOG_LEVELS,
    LOG_SCOPE_ENV,
    read_log_level,
    read_log_schema,
    read_log_target,
)
from incident_platform.tracing.run_logs import (
    EVENTS,
    LOG_EVENT_ROUTE_CHOSEN,
    LOG_PROBLEM_BACKUP_FULL,
    LOG_PROBLEM_BACKUP_READ_FAILED,
    LOG_PROBLEM_BACKUP_WRITE_FAILED,
    LOG_PROBLEM_BAD_SETTINGS,
    LOG_PROBLEM_QUEUE_FULL,
    LOG_PROBLEM_STOP_INCOMPLETE,
    LOG_PROBLEM_WRITE_FAILED,
    LOG_PROBLEM_WRITER_UNAVAILABLE,
    LogProblem,
    RunEvent,
    report_log_problem,
    run_logs_active,
    use_run_logs,
)

_BATCH = 100
_BATCH_WAIT = 0.25
_STOP_WAIT = 2.0
_SQL_TIMEOUT = 2.0
_NORMAL_LIMIT = 2048
_ALERT_LIMIT = 512
_BACKUP_LIMIT = 10 * 1024 * 1024
ProblemCounts = dict[tuple[LogProblem, int | None], tuple[int, int]]
_CHECK_LOGIN = """
    SELECT NOT rolsuper AND NOT rolbypassrls
       AND NOT pg_has_role(session_user, (
           SELECT relowner FROM pg_class WHERE oid = pg_catalog.to_regclass(:table)
       ), 'MEMBER')
       AND NOT has_any_column_privilege(session_user, :table, 'SELECT')
       AND {schema}.can_use_log_scope(:scope, 'write')
    FROM pg_roles WHERE rolname = session_user
"""
_CHECK_READER = """
    SELECT NOT rolsuper AND NOT rolbypassrls
       AND NOT pg_has_role(session_user, (
           SELECT relowner FROM pg_class WHERE oid = pg_catalog.to_regclass(:table)
       ), 'MEMBER')
       AND NOT has_any_column_privilege(session_user, :table, 'INSERT')
       AND NOT has_any_column_privilege(session_user, :table, 'UPDATE')
       AND NOT has_table_privilege(session_user, :table, 'DELETE')
       AND {schema}.can_use_log_scope(:scope, 'read')
    FROM pg_roles WHERE rolname = session_user
"""
_INSERT = """
    INSERT INTO {schema}.app_logs (
        event_id, scope_id, logged_at, level, event_name, module_name, stage,
        run_id, incident_id, trace_id, span_id, duration_ms, error_code, reason_code,
        result, source_kind, route_choice, route_name, state_version, http_status,
        provider_status, headers_seen, call_count, item_count
    ) VALUES (
        :event_id, :scope_id, :logged_at, :level, :event_name, :module_name, :stage,
        :run_id, :incident_id, :trace_id, :span_id, :duration_ms, :error_code, :reason_code,
        :result, :source_kind, :route_choice, :route_name, :state_version, :http_status,
        :provider_status, :headers_seen, :call_count, :item_count
    ) ON CONFLICT DO NOTHING
"""


class EventStore(Protocol):
    async def save(self, events: Sequence[RunEvent]) -> None: ...


def _log_schema(schema: str) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema):
        raise ValueError("invalid operational log schema")
    return f'"{schema}"'


class PostgresLogStore:
    def __init__(self, engine: AsyncEngine, scope_id: str, schema: str = "public") -> None:
        quoted_schema = _log_schema(schema)
        self._engine = engine
        self._scope = scope_id
        self._table = f"{quoted_schema}.app_logs"
        self._check = text(_CHECK_LOGIN.format(schema=quoted_schema))
        self._insert = text(_INSERT.format(schema=quoted_schema))

    async def save(self, events: Sequence[RunEvent]) -> None:
        # Keep the same event IDs if the server committed before the connection was lost.
        async with self._engine.begin() as connection:
            identity = (self._scope, self._table)
            if connection.info.get("checked_log_scope") != identity:
                allowed = await connection.scalar(
                    self._check, {"scope": self._scope, "table": self._table},
                )
                if allowed is not True:
                    raise PermissionError("operational log login needs scoped write access")
                connection.info["checked_log_scope"] = identity
            await connection.execute(
                self._insert, [event.database_row(self._scope) for event in events],
            )


class PostgresLogReader:
    """Read one scope through a PostgreSQL log reader login."""

    def __init__(self, engine: AsyncEngine, scope_id: str, schema: str = "public") -> None:
        quoted_schema = _log_schema(schema)
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", scope_id):
            raise ValueError("invalid operational log scope")
        self._engine = engine
        self._scope = scope_id
        self._table = f"{quoted_schema}.app_logs"
        self._check = text(_CHECK_READER.format(schema=quoted_schema))

    async def read_json_lines(
        self, *, since: datetime, limit: int = 200, min_level: int = logging.INFO,
        component: str | None = None, operation: str | None = None,
        run_id: str | None = None, sims_trace_id: str | None = None,
        incident_id: str | None = None, event_id: str | None = None,
        offset: int = 0,
    ) -> tuple[str, ...]:
        if (since.utcoffset() is None or not 1 <= limit <= 1000 or not 0 <= offset <= 10000
                or min_level not in LOG_LEVELS.values()):
            raise ValueError("invalid time, row limit or level for log read")
        event_names = [
            name for name, place in EVENTS.items()
            if (component is None or place.component == component)
            and (operation is None or place.operation == operation)
        ]
        filters = ["scope_id = :scope", "logged_at >= :since", "level >= :level",
                   "event_name = ANY(CAST(:events AS varchar[]))"]
        parameters = {"scope": self._scope, "since": since, "level": min_level,
                      "events": event_names, "limit": limit, "offset": offset}
        for column, value in (("run_id", run_id), ("trace_id", sims_trace_id),
                              ("incident_id", incident_id), ("event_id", event_id)):
            if value is not None:
                if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value):
                    raise ValueError("invalid log run or trace ID")
                filters.append(f"{column} = :{column}")
                parameters[column] = value
        query = text(f"""
            SELECT event_id, logged_at, level, event_name, run_id, incident_id, trace_id,
                   span_id, duration_ms, error_code, reason_code, result, source_kind,
                   route_choice, route_name, state_version, http_status, provider_status,
                   headers_seen, call_count, item_count
            FROM {self._table}
            WHERE {' AND '.join(filters)}
            ORDER BY logged_at DESC, event_id DESC LIMIT :limit OFFSET :offset
        """)
        async with self._engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION READ ONLY"))
            if await connection.scalar(self._check, {"scope": self._scope, "table": self._table}) is not True:
                raise PermissionError("operational log login needs scoped read-only access")
            rows = (await connection.execute(query, parameters)).mappings().all()
        # Text queries return their column names as strings.
        return tuple(
            RunEvent.from_database_row(cast(dict[str, object], dict(row))).to_log_json(
                level=cast(int, row["level"]),
            )
            for row in rows
        )


class SavedLogFile:
    """Keep at most two files and remove a batch after its last write."""

    def __init__(self, path: Path, scope: str) -> None:
        self._waiting = path
        self._sending = path.with_name(path.name + ".sending")
        self._prefix = (scope + "\t").encode()
        self._lock: int | None = None

    def open(self) -> None:
        # Only open the file backup when a path is configured.
        import fcntl

        directory = self._waiting.parent.lstat()
        if (
            not stat.S_ISDIR(directory.st_mode)
            or directory.st_uid != os.geteuid()
            or directory.st_mode & 0o077
        ):
            raise OSError("log backup must be in a private directory")
        lock = self._waiting.with_name(self._waiting.name + ".lock")
        fd = self._open_file(lock, os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise
        self._lock = fd

    def close(self) -> None:
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    @staticmethod
    def _open_file(path: Path, flags: int) -> int:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
        ):
            os.close(fd)
            raise OSError("log backup file must be private")
        return fd

    def save(self, events: Sequence[RunEvent]) -> int:
        """Save alarms first when there is limited room. Return the number dropped."""
        fd = self._open_file(self._waiting, os.O_APPEND | os.O_CREAT | os.O_WRONLY)
        dropped = 0
        with os.fdopen(fd, "ab") as file:
            size = os.fstat(file.fileno()).st_size
            for event in events:
                line = self._prefix + event.model_dump_json(exclude_none=True).encode() + b"\n"
                if size + len(line) > _BACKUP_LIMIT:
                    dropped += 1
                    continue
                file.write(line)
                size += len(line)
            file.flush()
            os.fsync(file.fileno())
        self._save_directory()
        return dropped

    def read(self, offset: int) -> tuple[list[RunEvent], int]:
        if not self._sending.exists():
            if offset:
                raise OSError("log backup changed while sending")
            try:
                self._waiting.replace(self._sending)
            except FileNotFoundError:
                return [], 0
            self._save_directory()
        with os.fdopen(self._open_file(self._sending, os.O_RDONLY), "rb") as file:
            if os.fstat(file.fileno()).st_size > _BACKUP_LIMIT:
                raise OSError("log backup is too large")
            file.seek(offset)
            batch: list[RunEvent] = []
            for _ in range(_BATCH):
                line = file.readline(4096)
                if not line:
                    break
                if not line.endswith(b"\n") or not line.startswith(self._prefix):
                    raise ValueError("log backup row is invalid")
                batch.append(RunEvent.model_validate_json(line[len(self._prefix):]))
            return batch, file.tell()

    def clear_sent(self) -> bool:
        self._sending.unlink(missing_ok=True)
        self._save_directory()
        return self._waiting.exists()

    def _save_directory(self) -> None:
        fd = os.open(self._waiting.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class RunLogWriter:
    def __init__(
        self, store: EventStore, min_level: int, backup: SavedLogFile | None,
        *, detail_percent: int = 100,
    ) -> None:
        self._store = store
        self._min_level = min_level
        self._backup = backup
        self._detail_percent = detail_percent
        self._file_write: asyncio.Task[int] | None = None
        self._alerts: deque[RunEvent] = deque()
        self._normal: deque[RunEvent] = deque()
        self._sending: list[RunEvent] = []
        self._wake = asyncio.Event()
        self._closing = False
        self._problems: ProblemCounts = {}
        self._report_task: asyncio.Task[None] | None = None
        self._task = asyncio.create_task(self._send())

    @property
    def min_level(self) -> int:
        return self._min_level

    def _held(self) -> int:
        return len(self._alerts) + len(self._normal) + len(self._sending)

    def put(self, event: RunEvent) -> None:
        if event.name == LOG_EVENT_ROUTE_CHOSEN and event.run is not None and self._detail_percent < 100:
            group = int.from_bytes(saved_content_hasher.start(event.run.run_id.encode()).digest()[:4])
            if group % 100 >= self._detail_percent:
                return
        level = event.place.level
        queue, limit = (self._alerts, _ALERT_LIMIT) if level >= logging.WARNING else (
            self._normal, _NORMAL_LIMIT,
        )
        if self._closing or self._task.done() or len(queue) >= limit:
            code: LogProblem = (
                LOG_PROBLEM_WRITER_UNAVAILABLE if self._closing or self._task.done() else LOG_PROBLEM_QUEUE_FULL
            )
            self._note_problem(code, held=self._held(), dropped=1, level=level)
            return
        queue.append(event)
        self._wake.set()

    def _note_problem(
        self, code: LogProblem, *, held: int = 0, dropped: int = 0, level: int | None = None,
    ) -> None:
        key = (code, level)
        _, already_dropped = self._problems.get(key, (0, 0))
        self._problems[key] = (held, dropped + already_dropped)
        if self._report_task is None or self._report_task.done():
            self._report_task = asyncio.create_task(self._report_problems(), context=Context())

    async def _report_problems(self) -> None:
        while self._problems:
            counts, self._problems = self._problems, {}
            await asyncio.to_thread(_report_counts, counts)

    def _take(self) -> list[RunEvent]:
        batch: list[RunEvent] = []
        for queue in (self._alerts, self._normal):
            while queue and len(batch) < _BATCH:
                batch.append(queue.popleft())
        return batch

    async def _save(self, events: Sequence[RunEvent]) -> bool:
        try:
            async with asyncio.timeout(_SQL_TIMEOUT):
                await self._store.save(events)
        except (SQLAlchemyError, OSError, RuntimeError):
            return False
        return True

    async def _save_for_later(self) -> bool:
        if self._backup is None:
            return False
        if self._file_write is None:
            if not self._sending:
                return False
            self._file_write = asyncio.create_task(
                asyncio.to_thread(self._backup.save, list(self._sending)),
            )
        try:
            dropped = await asyncio.shield(self._file_write)
        except (OSError, ValueError):
            self._file_write = None
            self._note_problem(LOG_PROBLEM_BACKUP_WRITE_FAILED, held=self._held())
            return False
        self._file_write = None
        self._sending.clear()
        if dropped:
            self._note_problem(LOG_PROBLEM_BACKUP_FULL, held=self._held(), dropped=dropped)
        return True

    async def _send(self) -> None:
        # Backup rows stay in the file until their last batch is acknowledged. A restart
        # can repeat writes without creating duplicate rows.
        backup = self._backup
        offset = 0
        delay = _BATCH_WAIT
        send_new_events = True
        while True:
            # Give new warnings a turn between disk batches. Keep draining the disk
            # even when events keep arriving.
            if backup is not None and (not send_new_events or not self._held()):
                try:
                    events, end = await _finish_log_task(
                        asyncio.create_task(asyncio.to_thread(backup.read, offset)),
                    )
                    if not events:
                        more_saved = await _finish_log_task(
                            asyncio.create_task(asyncio.to_thread(backup.clear_sent)),
                        )
                        offset = 0
                        if not more_saved:
                            backup = None
                        continue
                except (OSError, ValueError):
                    self._note_problem(LOG_PROBLEM_BACKUP_READ_FAILED, held=self._held())
                    backup = None
                else:
                    if await self._save(events):
                        offset, delay = end, _BATCH_WAIT
                        send_new_events = True
                        continue
                    self._note_problem(LOG_PROBLEM_WRITE_FAILED, held=self._held() + len(events))
                    if self._closing:
                        return
                    if not self._sending:
                        self._sending = self._take()
                    await self._save_for_later()
                    send_new_events = True
                    await asyncio.sleep(delay)
                    delay = min(30.0, delay * 2)
                    continue
            if not self._sending:
                if not self._held():
                    if self._closing:
                        return
                    self._wake.clear()
                    await self._wake.wait()
                if backup is None and not self._closing and self._held() < _BATCH:
                    await asyncio.sleep(_BATCH_WAIT)
                self._sending = self._take()
                if not self._sending:
                    continue
            if await self._save(self._sending):
                self._sending.clear()
                delay = _BATCH_WAIT
                send_new_events = False
                continue
            self._note_problem(LOG_PROBLEM_WRITE_FAILED, held=self._held())
            if self._closing:
                return
            if await self._save_for_later() and backup is None:
                backup, offset = self._backup, 0
            await asyncio.sleep(delay)
            delay = min(30.0, delay * 2)

    async def close(self) -> None:
        self._closing = True
        self._wake.set()
        done, _ = await asyncio.wait({self._task}, timeout=_STOP_WAIT)
        if not done:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        elif self._task.exception() is not None:
            self._note_problem(LOG_PROBLEM_WRITER_UNAVAILABLE, held=self._held())
        if self._file_write is not None:
            await self._save_for_later()
        if self._held():
            events = [*self._alerts, *self._normal, *self._sending]
            events.sort(key=lambda event: event.place.level, reverse=True)
            dropped = len(events)
            if self._backup is not None:
                try:
                    dropped = await asyncio.to_thread(self._backup.save, events)
                except (OSError, ValueError):
                    self._note_problem(LOG_PROBLEM_BACKUP_WRITE_FAILED, held=len(events))
            self._note_problem(LOG_PROBLEM_STOP_INCOMPLETE, held=len(events) - dropped, dropped=dropped)
        # A task can still hold a reference to the closed writer through its context.
        self._alerts.clear()
        self._normal.clear()
        self._sending.clear()
        await self._wait_for_report()

    async def _wait_for_report(self) -> None:
        if self._report_task is not None:
            await asyncio.wait({self._report_task}, timeout=_STOP_WAIT)


def _report_counts(counts: ProblemCounts) -> None:
    for (code, level), (held, dropped) in counts.items():
        report_log_problem(code, held=held, dropped=dropped, level=level)


@dataclass(frozen=True, slots=True)
class LogSettings:
    url: URL
    scope: str
    level: int
    backup: Path | None
    schema: str
    detail_percent: int

    @classmethod
    def from_env(cls) -> "LogSettings | None":
        raw_url, scope = read_log_target()
        if not raw_url and not scope:
            return None
        url = make_url(raw_url)
        level = read_log_level()
        backup = read_environment("SIMS_LOG_BACKUP_FILE", "")
        schema = read_log_schema()
        detail_percent = int(read_environment("SIMS_LOG_DETAIL_PERCENT", "100"))
        if (
            url.drivername != "postgresql+asyncpg" or not url.username
            or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", scope)
            or not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", schema)
            or not 0 <= detail_percent <= 100
            or (backup and not Path(backup).is_absolute())
        ):
            raise ValueError("invalid operational log settings")
        return cls(
            url, scope, level, Path(backup) if backup else None, schema, detail_percent,
        )


async def _finish_log_task[Result](task: asyncio.Task[Result]) -> Result:
    # Keep the file lock and pool until this work ends, even if the caller cancels.
    interrupted = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as error:
            if interrupted is None:
                interrupted = error
    if interrupted is not None:
        if not task.cancelled():
            task.exception()
        raise interrupted
    return task.result()


async def _close_run_logs(
    writer: RunLogWriter | None, backup: SavedLogFile | None, engine: AsyncEngine,
) -> None:
    try:
        if writer is not None:
            await writer.close()
    finally:
        try:
            if backup is not None:
                backup.close()
        finally:
            try:
                await engine.dispose()
            except (SQLAlchemyError, OSError, RuntimeError):
                report_log_problem(LOG_PROBLEM_WRITER_UNAVAILABLE)


@asynccontextmanager
async def open_run_logs() -> AsyncIterator[RunLogWriter | None]:
    # A command may call another runner. Share its writer rather than starting a second queue.
    if run_logs_active():
        yield None
        return
    try:
        settings = LogSettings.from_env()
        engine = (
            create_async_engine(
                settings.url, hide_parameters=True, pool_size=1, max_overflow=0, pool_timeout=1,
                connect_args={
                    "timeout": 1.0, "command_timeout": _SQL_TIMEOUT,
                    "server_settings": {
                        "statement_timeout": "1800", "application_name": "sims_log_writer",
                    },
                },
            ) if settings is not None else None
        )
    except (SQLAlchemyError, ImportError, ValueError):
        report_log_problem(LOG_PROBLEM_BAD_SETTINGS)
        yield None
        return
    if engine is None or settings is None:
        yield None
        return
    backup = SavedLogFile(settings.backup, settings.scope) if settings.backup is not None else None
    writer = None
    try:
        if backup is not None:
            try:
                await _finish_log_task(asyncio.create_task(asyncio.to_thread(backup.open)))
            except (OSError, ImportError):
                report_log_problem(LOG_PROBLEM_BACKUP_WRITE_FAILED)
                backup = None
        writer = RunLogWriter(
            PostgresLogStore(engine, settings.scope, settings.schema), settings.level, backup,
            detail_percent=settings.detail_percent,
        )
        with use_run_logs(writer):
            yield writer
    finally:
        await _finish_log_task(asyncio.create_task(_close_run_logs(writer, backup, engine)))


async def _read_logs(args: Namespace) -> tuple[str, ...]:
    url = make_url(read_environment("SIMS_LOG_READ_DATABASE_URL", ""))
    if url.drivername != "postgresql+asyncpg" or not url.username:
        raise ValueError("log reader requires a PostgreSQL login")
    engine = create_async_engine(
        url, hide_parameters=True, pool_size=1, max_overflow=0,
        connect_args={"timeout": 2.0, "command_timeout": 5.0},
    )
    try:
        reader = PostgresLogReader(engine, read_environment(LOG_SCOPE_ENV, ""),
                                  read_log_schema())
        return await reader.read_json_lines(
            since=datetime.now(UTC) - timedelta(minutes=args.minutes), limit=args.limit,
            min_level=LOG_LEVELS[args.level], component=args.component, operation=args.operation,
            run_id=args.run_id, sims_trace_id=args.sims_trace_id,
        )
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="Read PostgreSQL logs as JSON lines.")
    parser.add_argument("--minutes", type=int, default=60, help="How far back to read")
    parser.add_argument("--limit", type=int, default=200, help="Most rows to read, up to 1000")
    parser.add_argument("--level", choices=LOG_LEVELS, default="INFO", help="Lowest level to include")
    parser.add_argument("--component", choices=sorted({place.component for place in EVENTS.values()}))
    parser.add_argument("--operation", choices=sorted({place.operation for place in EVENTS.values()}))
    parser.add_argument("--run-id")
    parser.add_argument("--sims-trace-id")
    args = parser.parse_args(argv)
    if not 1 <= args.minutes <= 30 * 24 * 60 or not 1 <= args.limit <= 1000:
        parser.error("choose 1 to 43,200 minutes and 1 to 1,000 rows")
    try:
        lines = asyncio.run(_read_logs(args))
    except (SQLAlchemyError, ValueError, OSError, RuntimeError, ImportError):
        parser.exit(1, "Could not read logs. Check the database login, scope and schema.\n")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
