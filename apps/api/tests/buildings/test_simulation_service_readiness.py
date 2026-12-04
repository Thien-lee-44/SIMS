"""Check the demo connects to the given simulation service."""

from unittest.mock import MagicMock

import httpx
import pytest

from incident_platform.buildings.simulation import service_readiness

_ADDRESS = "http://127.0.0.1:5000"


def test_wait_uses_the_given_address_and_retries_unavailable_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.return_value.__enter__.return_value.get.side_effect = [
        httpx.ConnectError("Could not connect"), httpx.Response(503), httpx.Response(200),
    ]
    monkeypatch.setattr(service_readiness.httpx, "Client", client)
    monkeypatch.setattr(service_readiness, "sleep", MagicMock())

    service_readiness.wait_for_simulation(_ADDRESS)

    client.assert_called_once_with(base_url=_ADDRESS, trust_env=False, follow_redirects=False)
    requests = client.return_value.__enter__.return_value.get.call_args_list
    assert [call.args for call in requests] == [("/testcases",)] * 3


def test_wait_gives_up_when_service_does_not_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.return_value.__enter__.return_value.get.side_effect = httpx.ConnectError("Could not connect")
    monkeypatch.setattr(service_readiness.httpx, "Client", client)
    clock = MagicMock(side_effect=[0.0, 0.0, 1.0, 1.0])
    monkeypatch.setattr(service_readiness, "monotonic", clock)

    with pytest.raises(ValueError, match="did not answer in time"):
        service_readiness.wait_for_simulation(_ADDRESS, timeout_seconds=1.0)


def test_wait_rejects_a_service_on_another_machine() -> None:
    with pytest.raises(ValueError, match="loopback"):
        service_readiness.wait_for_simulation("http://192.0.2.1:5000")
