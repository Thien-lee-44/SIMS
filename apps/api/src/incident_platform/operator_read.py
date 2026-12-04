"""Read saved operator records through a loopback-only, token-checked API."""

import asyncio
import json
import logging
import os
import re
import stat
from datetime import UTC, datetime, timedelta
from hmac import compare_digest
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from incident_platform.common.environment import read_environment
from incident_platform.common.files import open_file_for_reading
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.persistence.log_store import PostgresLogReader


class OperatorRecords:
    def __init__(self, logs: PostgresLogReader | None, reviews: Path | None) -> None:
        self.logs = logs
        self.reviews = reviews


def check_private_review_location(records: OperatorRecords, web: Path) -> None:
    if records.reviews is not None and records.reviews.resolve().is_relative_to(web.resolve()):
        raise ValueError("Keep saved response reviews outside the served web directory.")


def configured_operator_records() -> tuple[OperatorRecords, AsyncEngine | None]:
    database_url = read_environment("SIMS_LOG_READ_DATABASE_URL", "")
    engine = None
    logs = None
    if database_url:
        url = make_url(database_url)
        if url.drivername != "postgresql+asyncpg" or not url.username:
            raise ValueError("The operator log reader needs a PostgreSQL login.")
        engine = create_async_engine(url, hide_parameters=True, pool_size=1, max_overflow=0,
                                     connect_args={"timeout": 2.0, "command_timeout": 5.0})
        logs = PostgresLogReader(engine, read_environment("SIMS_LOG_SCOPE", ""),
                                 read_environment("SIMS_LOG_SCHEMA", "public"))
    review_file = read_environment("SIMS_RESPONSE_REVIEW_FILE", "")
    return OperatorRecords(logs, Path(review_file) if review_file else None), engine


def _review_rows(path: Path) -> list[dict[str, object]]:
    directory = path.parent.lstat()
    info = path.lstat()
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid()
            or directory.st_mode & 0o077
            or not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_nlink != 1 or info.st_mode & 0o077
            or info.st_size > 16 * 1024 * 1024):
        raise OSError("The saved response review file is unavailable.")
    rows: list[dict[str, object]] = []
    run_ids: set[str] = set()
    bytes_read = 0
    with os.fdopen(open_file_for_reading(path), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened)
                or opened.st_size > 16 * 1024 * 1024):
            raise OSError("The saved response review file is unavailable.")
        while line := stream.readline(1024 * 1024 + 1):
            bytes_read += len(line)
            if len(line) > 1024 * 1024 or bytes_read > 16 * 1024 * 1024 or len(rows) >= 10000:
                raise ValueError("The saved response review file exceeds its read limit.")
            value = strict_json_loads(line)
            if not isinstance(value, dict) or value.get("schema_id") != "model_response_review":
                raise ValueError("The saved response review file contains an invalid record.")
            if not all(isinstance(value.get(name), str) for name in (
                "run_id", "baseline", "case_id", "status",
                "condition", "scenario_input_id",
            )):
                raise ValueError("The saved response review file contains an invalid run identity.")
            run_id = value["run_id"]
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", run_id) or run_id in run_ids:
                raise ValueError("The saved response review file repeats or changes a run ID.")
            invalid_output = any(
                name not in value or (value[name] is not None and not isinstance(value[name], dict))
                for name in ("accepted_output", "unaccepted_structured_candidate")
            )
            both_outputs = (value.get("accepted_output") is not None
                            and value.get("unaccepted_structured_candidate") is not None)
            invalid_outcome = (value.get("final_outcome") is not None
                               and not isinstance(value["final_outcome"], str))
            if invalid_outcome or type(value.get("repetition")) is not int or invalid_output or both_outputs:
                raise ValueError("The saved response review file contains an invalid output.")
            for name in ("accepted_output", "unaccepted_structured_candidate"):
                output = value[name]
                if output is not None and (output.get("run_id") != value["run_id"]
                                           or not isinstance(output.get("incident_id"), str)):
                    raise ValueError("The saved response output has a different run identity.")
            run_ids.add(run_id)
            rows.append(value)
    return rows


def create_operator_router(
    records: OperatorRecords, access_key: str, *, authority: str | None = None,
    clients: frozenset[str] = frozenset(("127.0.0.1", "::1")),
) -> APIRouter:
    if not access_key:
        raise ValueError("Set an operator access key before enabling saved-record routes.")
    router = APIRouter(prefix="/internal/operator", tags=["operator"])

    def authorize(request: Request, response: Response) -> None:
        supplied = request.headers.get("authorization", "")
        if (
            request.client is None
            or request.client.host not in clients
            or (authority is not None and request.headers.get("host") != authority)
            or not compare_digest(supplied, "Bearer " + access_key)
        ):
            raise HTTPException(403, "Sign in with your operator access key.")
        response.headers["Cache-Control"] = "no-store"

    async def saved_reviews() -> list[dict[str, object]]:
        if records.reviews is None:
            raise HTTPException(503, "Saved response reviews are not configured.")
        try:
            return await asyncio.to_thread(_review_rows, records.reviews)
        except FileNotFoundError as error:
            raise HTTPException(503, "Saved response reviews are unavailable.") from error
        except (ValueError, InvalidJsonError) as error:
            raise HTTPException(409, "The saved response review file contains invalid records.") from error
        except OSError as error:
            raise HTTPException(503, "Saved response reviews could not be read.") from error

    @router.get("/session", dependencies=[Depends(authorize)])
    async def read_session() -> dict[str, bool]:
        """Confirm the supplied credential without reading records or granting access."""
        return {"authenticated": True}

    @router.get("/capabilities", dependencies=[Depends(authorize)])
    async def read_capabilities() -> dict[str, bool]:
        return {"benchmark_results": records.reviews is not None, "logs": records.logs is not None}

    @router.get("/logs", dependencies=[Depends(authorize)])
    async def read_logs(
        minutes: Annotated[int, Query(ge=1, le=43200)] = 60,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
        offset: Annotated[int, Query(ge=0, le=10000)] = 0,
        level: Annotated[str, Query()] = "INFO",
        component: Annotated[str | None, Query(max_length=128)] = None,
        run_id: Annotated[str | None, Query(max_length=128)] = None,
        incident_id: Annotated[str | None, Query(max_length=128)] = None,
        event_id: Annotated[str | None, Query(max_length=128)] = None,
    ) -> dict[str, object]:
        if records.logs is None:
            raise HTTPException(503, "Operational logs are not configured.")
        levels = {
            "DEBUG": logging.DEBUG, "INFO": logging.INFO,
            "WARNING": logging.WARNING, "ERROR": logging.ERROR,
        }
        if level not in levels:
            raise HTTPException(422, "Choose a supported log level.")
        if any(value is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", value)
               for value in (run_id, incident_id, event_id)):
            raise HTTPException(422, "Choose a valid run or incident ID.")
        try:
            lines = await records.logs.read_json_lines(
                since=datetime.now(UTC) - timedelta(minutes=minutes), limit=limit + 1,
                min_level=levels[level], component=component, run_id=run_id,
                incident_id=incident_id, event_id=event_id, offset=offset,
            )
        except ValueError as error:
            raise HTTPException(409, "The saved log contains an invalid event.") from error
        except PermissionError as error:
            raise HTTPException(403, "The log reader has no access to this scope.") from error
        except (SQLAlchemyError, OSError) as error:
            raise HTTPException(503, "Operational logs are unavailable.") from error
        return {"items": [json.loads(line) for line in lines[:limit]], "limit": limit,
                "offset": offset, "has_more": len(lines) > limit}

    @router.get("/reviews", dependencies=[Depends(authorize)])
    async def read_reviews(limit: Annotated[int, Query(ge=1, le=200)] = 100,
                           offset: Annotated[int, Query(ge=0, le=10000)] = 0,
                           search: str = "", outcome: str = "") -> dict[str, object]:
        if len(search) > 128 or len(outcome) > 128 or not re.fullmatch(r"[A-Za-z0-9._:-]*", outcome):
            raise HTTPException(422, "Choose a shorter search or a valid outcome.")
        rows = await saved_reviews()
        ordered = [row for row in reversed(rows)
                   if (not search or search.casefold() in str(row["run_id"]).casefold()
                       or search.casefold() in str(row["case_id"]).casefold())
                   and (not outcome or row["final_outcome"] == outcome)]
        return {"items": ordered[offset:offset + limit], "limit": limit,
                "offset": offset, "has_more": len(ordered) > offset + limit}

    @router.get("/reviews/{run_id}", dependencies=[Depends(authorize)])
    async def read_review(run_id: str) -> dict[str, object]:
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", run_id):
            raise HTTPException(422, "Choose a valid run ID.")
        for row in await saved_reviews():
            if row["run_id"] == run_id:
                return row
        raise HTTPException(404, "No saved response review exists for this run.")

    return router
