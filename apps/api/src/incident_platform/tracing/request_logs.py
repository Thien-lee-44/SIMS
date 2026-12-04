"""Record checked HTTP request details through the app's log receiver."""

from time import perf_counter
from typing import TypedDict, cast

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from incident_platform.tracing.run_logs import (
    LOG_CODE_REQUEST_FAILED,
    LOG_EVENT_REQUEST_DONE,
    LOG_EVENT_REQUEST_FAILED,
    RouteName,
    RunLogReceiver,
    use_run_logs,
    write_run_log,
)


class RequestLogState(TypedDict):
    run_log_receiver: RunLogReceiver | None


class RequestLogs:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        state = cast(RequestLogState, scope.get("state", {}))
        receiver = state.get("run_log_receiver")
        if scope["type"] != "http" or receiver is None:
            await self._app(scope, receive, send)
            return

        status: int | None = None

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        started = perf_counter()
        with use_run_logs(receiver):
            try:
                await self._app(scope, receive, send_response)
            except Exception:
                # A failed handler may never send an HTTP status.
                self._record(scope, started, status, failed=True)
                raise
            else:
                self._record(scope, started, status, failed=status is not None and status >= 500)

    @staticmethod
    def _record(scope: Scope, started: float, status: int | None, *, failed: bool) -> None:
        # Only registered handler names can become route labels.
        name = getattr(scope.get("route"), "name", None)
        route: RouteName
        if name == "health":
            route = "health"
        elif name == "ingest_evidence":
            route = "evidence_submission"
        else:
            route = "other"
        write_run_log(
            LOG_EVENT_REQUEST_FAILED if failed else LOG_EVENT_REQUEST_DONE,
            code=LOG_CODE_REQUEST_FAILED if failed else None,
            route_name=route,
            http_status=status,
            duration_ms=round((perf_counter() - started) * 1000),
        )
