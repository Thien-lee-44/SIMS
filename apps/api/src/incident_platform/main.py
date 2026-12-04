from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncEngine

from incident_platform.common.environment import read_environment
from incident_platform.operator_read import (
    OperatorRecords,
    check_private_review_location,
    configured_operator_records,
    create_operator_router,
)
from incident_platform.tracing.log_settings import read_log_target
from incident_platform.tracing.request_logs import RequestLogs, RequestLogState

if TYPE_CHECKING:
    from starlette.types import Lifespan

    from incident_platform.ingestion.api_router import IngestEvidence
    from incident_platform.tracing.run_logs import RunLogReceiver


type OpenRequestLogs = Callable[[], AbstractAsyncContextManager[RunLogReceiver | None]]


@asynccontextmanager
async def _open_request_logs() -> AsyncIterator[RunLogReceiver | None]:
    if not any(read_log_target()):
        yield None
        return
    from incident_platform.persistence.log_store import open_run_logs

    async with open_run_logs() as receiver:
        yield receiver


def create_app(
    ingest: IngestEvidence | None = None,
    *,
    enable_scenario_ingestion: bool = False,
    open_logs: OpenRequestLogs = _open_request_logs,
    operator_records: OperatorRecords | None = None,
    operator_key: str | None = None,
    operator_web: Path | None = None,
    operator_engine: AsyncEngine | None = None,
) -> FastAPI:
    """Build the API with the services needed by the enabled routes."""

    if ingest is not None and not enable_scenario_ingestion:
        raise ValueError("Evidence ingestion requires enable_scenario_ingestion=True.")
    if enable_scenario_ingestion and ingest is None:
        raise ValueError("Provide an evidence ingestion service to enable the scenario route.")

    @asynccontextmanager
    async def serve(_app: FastAPI) -> AsyncIterator[RequestLogState | None]:
        try:
            async with open_logs() as receiver:
                yield None if receiver is None else {"run_log_receiver": receiver}
        finally:
            if operator_engine is not None:
                await operator_engine.dispose()

    app = FastAPI(
        title="Smart Incident Management System API",
        version="0.1.0",
        # Startup can yield no state when logging is off, or provide the receiver when it is on.
        lifespan=cast("Lifespan[FastAPI]", serve),
    )
    app.add_middleware(RequestLogs)
    if ingest is not None:
        from incident_platform.ingestion.api_router import create_evidence_router

        app.include_router(create_evidence_router(ingest))
    if operator_records is not None:
        if operator_key is None:
            raise ValueError("Set an operator access key.")
        app.include_router(create_operator_router(operator_records, operator_key))

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    if operator_web is not None:
        if not (operator_web / "index.html").is_file():
            raise ValueError("Build the web app before serving it.")
        if operator_records is not None:
            check_private_review_location(operator_records, operator_web)
        app.mount("/", StaticFiles(directory=operator_web, html=True))

    return app


def _configured_app() -> FastAPI:
    key = read_environment("SIMS_OPERATOR_ACCESS_KEY", "")
    if not key:
        return create_app()
    records, engine = configured_operator_records()
    web = read_environment("SIMS_OPERATOR_WEB_DIR", "")
    return create_app(
        operator_records=records,
        operator_key=key, operator_web=Path(web) if web else None, operator_engine=engine,
    )


app = _configured_app()
