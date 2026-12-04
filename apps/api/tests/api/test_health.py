import pytest
from fastapi.testclient import TestClient
from starlette.types import Message

from incident_platform.main import app, create_app
from incident_platform.tracing.log_settings import LOG_DATABASE_URL_ENV, LOG_SCOPE_ENV


def test_health_route_starts_without_optional_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(LOG_DATABASE_URL_ENV, raising=False)
    monkeypatch.delenv(LOG_SCOPE_ENV, raising=False)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_api_starts_without_request_state_when_logging_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LOG_DATABASE_URL_ENV, raising=False)
    monkeypatch.delenv(LOG_SCOPE_ENV, raising=False)
    outgoing: list[Message] = []
    incoming: list[Message] = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]

    async def receive() -> Message:
        return incoming.pop(0)

    async def send(message: Message) -> None:
        outgoing.append(message)

    await create_app()({"type": "lifespan"}, receive, send)
    assert outgoing == [
        {"type": "lifespan.startup.complete"},
        {"type": "lifespan.shutdown.complete"},
    ]


def test_health_route_reports_bad_log_settings_without_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    private_value = "sample-log-setting"
    url = f"postgresql+asyncpg://test:test@127.0.0.1:{private_value}/test"
    monkeypatch.setenv(LOG_DATABASE_URL_ENV, url)
    monkeypatch.setenv(LOG_SCOPE_ENV, "sample-site")
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert "code=bad_settings" in caplog.text
    assert private_value not in caplog.text
