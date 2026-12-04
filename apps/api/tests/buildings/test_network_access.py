from pathlib import Path

import pytest
from fastapi import HTTPException, Request, Response

from incident_platform.buildings.simulation.network_access import (
    checked_simulator_url,
    existing_access_key,
    operator_clients,
)
from incident_platform.buildings.simulation.simulation_view import check_operator_access


def request(*, peer="172.17.0.1", host="127.0.0.1:4176", origin="http://127.0.0.1:4176",
            authorization="Bearer unit-test-operator-key"):
    headers = [(b"host", host.encode()), (b"origin", origin.encode()),
               (b"authorization", authorization.encode())]
    return Request({"type": "http", "method": "POST", "path": "/simulation/run",
                    "headers": headers, "client": (peer, 1234)})


def test_private_ingress_keeps_bearer_host_and_origin_checks():
    allowed = operator_clients("172.17.0.1")
    check_operator_access(request(), Response(), "127.0.0.1:4176", "unit-test-operator-key", clients=allowed)
    for changed in [{"peer": "172.17.0.2"}, {"host": "example.com"},
                    {"origin": "http://example.com"}, {"authorization": ""}]:
        with pytest.raises(HTTPException) as error:
            check_operator_access(request(**changed), Response(), "127.0.0.1:4176",
                                  "unit-test-operator-key", clients=allowed)
        assert error.value.status_code == 403
    with pytest.raises(HTTPException):
        check_operator_access(request(), Response(), "127.0.0.1:4176", "unit-test-operator-key")


@pytest.mark.parametrize("address", ["8.8.8.8", "0.0.0.0", "224.0.0.1"])
def test_ingress_must_be_one_explicit_private_address(address):
    with pytest.raises(ValueError):
        operator_clients(address)


def test_simulator_host_is_explicit_and_private(monkeypatch):
    from incident_platform.buildings.simulation import network_access
    assert checked_simulator_url("http://127.0.0.1:50343") == "http://127.0.0.1:50343"
    with pytest.raises(ValueError):
        checked_simulator_url("http://unregistered.local")
    monkeypatch.setattr(network_access, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("172.17.0.1", 50343))])
    assert checked_simulator_url("http://local-simulator:50343", "local-simulator") == "http://local-simulator:50343"
    monkeypatch.setattr(network_access, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("8.8.8.8", 50343))])
    with pytest.raises(ValueError):
        checked_simulator_url("http://local-simulator:50343", "local-simulator")
    with pytest.raises(ValueError):
        checked_simulator_url("http://user:password@local-simulator:50343", "local-simulator")


def test_existing_key_is_read_only_private_and_never_rotated(tmp_path: Path):
    path = tmp_path / "key"
    path.write_text("unit-test-operator-key")
    path.chmod(0o600)
    assert existing_access_key(path) == "unit-test-operator-key"
    assert path.read_text() == "unit-test-operator-key"
    path.chmod(0o644)
    with pytest.raises(ValueError):
        existing_access_key(path)


def test_readiness_accepts_only_explicit_private_simulator(monkeypatch):
    from incident_platform.buildings.simulation import network_access, service_readiness
    calls = []
    monkeypatch.setattr(network_access, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("172.17.0.1", 80))])

    class Client:
        def __init__(self, **kwargs):
            calls.append(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get(self, path, **kwargs):
            assert path == "/testcases"
            return type("Reply", (), {"status_code": 200})()

    monkeypatch.setattr(service_readiness.httpx, "Client", Client)
    service_readiness.wait_for_simulation("http://local-simulator", trusted_host="local-simulator")
    assert calls[0]["base_url"] == "http://local-simulator"
    with pytest.raises(ValueError):
        service_readiness.wait_for_simulation("http://local-simulator")
