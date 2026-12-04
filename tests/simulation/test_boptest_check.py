"""Check the simulator with scripted HTTP replies."""

import json
from pathlib import Path

import httpx
import pytest
from incident_platform.buildings.design.modelica import generate_model
from incident_platform.buildings.design.spec import load_building_spec
from incident_platform.buildings.simulation.boptest import (
    BoptestSession,
    SimulationOutcomeUnknown,
    loopback_url,
)
from incident_platform.buildings.simulation.boptest_check import check_boptest
from incident_platform.buildings.simulation.signal_map import SignalMap
from incident_platform.contracts.strict_json import strict_json_loads
from pydantic import JsonValue

_DESIGN = Path(__file__).resolve().parents[2] / "simulation/one_room/building.json"
_TEST_ID = "a3982dc4-c5a5-44a8-8c46-047e152f59e0"
_CASE = "test_building"


@pytest.mark.parametrize("failure", [None, "wrong_unit", "lost_reply"])
def test_runtime_checks_signals_and_ends_one_test_case(failure: str | None) -> None:
    spec = load_building_spec(_DESIGN.read_bytes())
    ports = SignalMap.model_validate(strict_json_loads(generate_model(spec)["signal_map.json"]))
    measurements: dict[str, JsonValue] = {
        point.point: {"Unit": point.unit} for point in ports.measurements
    }
    inputs: dict[str, JsonValue] = {}
    for point in ports.inputs:
        inputs[point.point] = {"Unit": point.unit, "Minimum": point.min, "Maximum": point.max}
        inputs[point.activation_point] = {"Unit": None}
    if failure == "wrong_unit":
        measurements[ports.measurements[0].point] = {"Unit": "degC"}
    calls: list[tuple[str, str]] = []

    def sample(time: float, flow: float) -> dict[str, JsonValue]:
        return {
            "time": time, ports.measurements[0].point: 297.0, ports.measurements[1].point: flow,
        }

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append((request.method, path))
        if path == f"/testcases/{_CASE}/select":
            return httpx.Response(200, json={"testid": _TEST_ID})
        if path == f"/stop/{_TEST_ID}":
            return httpx.Response(200)
        action = path.split("/")[1]
        payload: JsonValue
        match action:
            case "initialize":
                payload = sample(0, 0.5)
            case "step":
                payload = 300
            case "inputs":
                payload = inputs
            case "measurements":
                payload = measurements
            case "advance":
                if failure == "lost_reply":
                    raise httpx.ReadTimeout("Reply took too long.", request=request)
                changes = json.loads(request.content)
                payload = sample(600, 0.25) if changes else sample(300, 0.5)
            case _:
                pytest.fail(f"Unexpected request: {action}")
        return httpx.Response(200, json={"status": 200, "payload": payload})

    with httpx.Client(
        base_url=loopback_url("http://127.0.0.1:32112"), transport=httpx.MockTransport(handle),
    ) as client:
        if failure == "wrong_unit":
            with pytest.raises(ValueError, match="different unit"):
                check_boptest(client, _CASE, ports)
        elif failure == "lost_reply":
            with pytest.raises(SimulationOutcomeUnknown):
                check_boptest(client, _CASE, ports)
        else:
            result = check_boptest(client, _CASE, ports)
            assert result["stopped"] is True
            assert result["step_seconds"] == 300
            assert result["fan_step"] == sample(600, 0.25)
    assert calls.count(("POST", f"/advance/{_TEST_ID}")) == (2 if failure is None else 1)
    assert calls[-1] == ("PUT", f"/stop/{_TEST_ID}")
    assert calls.count(calls[-1]) == 1


@pytest.mark.parametrize(
    "address", ["https://127.0.0.1", "http://192.0.2.1:80", "http://127.0.0.1/test"],
)
def test_runtime_check_keeps_simulator_requests_on_this_machine(address: str) -> None:
    with pytest.raises(ValueError, match="BOPTEST"):
        loopback_url(address)


def test_stop_accepts_only_the_matching_ended_session() -> None:
    error = {"param": "testid", "value": _TEST_ID, "msg": f"Invalid testid: {_TEST_ID}"}

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"errors": [error]})

    with httpx.Client(base_url="http://127.0.0.1:32112", transport=httpx.MockTransport(handle)) as client:
        session = BoptestSession(client, _TEST_ID)
        session.stop()
        error["param"] = "unexpected_setting"
        with pytest.raises(httpx.HTTPStatusError):
            session.stop()


@pytest.mark.parametrize("confirmed", [10, 300])
def test_communication_step_is_written_and_confirmed(confirmed: int) -> None:
    calls: list[tuple[str, str]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "PUT":
            assert json.loads(request.content) == {"step": 10}
        return httpx.Response(200, json={"status": 200, "payload": confirmed})

    with httpx.Client(base_url="http://127.0.0.1:32112", transport=httpx.MockTransport(handle)) as client:
        session = BoptestSession(client, _TEST_ID)
        if confirmed == 10:
            session.set_step(10)
        else:
            with pytest.raises(ValueError, match="did not confirm"):
                session.set_step(10)
    assert calls == [("PUT", f"/step/{_TEST_ID}"), ("GET", f"/step/{_TEST_ID}")]


@pytest.mark.parametrize("seconds", [True, 0, -1, 1.5])
def test_invalid_communication_step_is_rejected_before_http(seconds: object) -> None:
    with (
        httpx.Client(base_url="http://127.0.0.1:32112") as client,
        pytest.raises(ValueError, match="positive whole number"),
    ):
        BoptestSession(client, _TEST_ID).set_step(seconds)
