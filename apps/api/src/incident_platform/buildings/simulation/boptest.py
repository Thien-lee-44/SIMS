"""Open and stop a checked test case in the separate BOPTEST simulator."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from ipaddress import ip_address
from math import isfinite
from typing import Final
from urllib.parse import quote, urlsplit
from uuid import UUID

import httpx
from pydantic import JsonValue, TypeAdapter

from incident_platform.buildings.simulation.signal_map import SignalMap

_OBJECT = TypeAdapter(dict[str, JsonValue])
_HTTP_OK: Final = 200


class SimulationOutcomeUnknown(ValueError):
    """The client could not tell whether a simulation step ran."""


def loopback_url(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http" or url.username is not None or url.password is not None
        or url.hostname is None or url.path not in ("", "/") or url.query or url.fragment
    ):
        raise ValueError("Use the HTTP address of the BOPTEST service on this machine.")
    if not ip_address(url.hostname).is_loopback:
        raise ValueError("Use a loopback address for the BOPTEST check.")
    return value.rstrip("/")


def _object(value: object) -> dict[str, JsonValue]:
    return _OBJECT.validate_python(value, strict=True)


def read_number(sample: dict[str, JsonValue], key: str) -> float:
    value = sample.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"BOPTEST did not give a finite number for {key}.")
    return float(value)


@dataclass(frozen=True, slots=True)
class BoptestSession:
    client: httpx.Client
    session_id: str

    def _call(
        self, method: str, action: str, body: dict[str, JsonValue] | None = None
    ) -> JsonValue:
        response = self.client.request(method, f"/{action}/{self.session_id}", json=body)
        reply = _object(response.raise_for_status().json())
        if reply.get("status") != _HTTP_OK:
            raise ValueError(f"BOPTEST did not complete {action}.")
        return reply.get("payload")

    def initialize(self) -> dict[str, JsonValue]:
        return _object(self._call("PUT", "initialize", {"start_time": 0, "warmup_period": 0}))

    def step_seconds(self) -> float:
        return read_number({"step": self._call("GET", "step")}, "step")

    def set_step(self, seconds: int) -> None:
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
            raise ValueError("The communication step must be a positive whole number of seconds.")
        self._call("PUT", "step", {"step": seconds})
        if self.step_seconds() != seconds:
            raise ValueError("BOPTEST did not confirm the requested communication step.")

    def measurements(self) -> dict[str, JsonValue]:
        return _object(self._call("GET", "measurements"))

    def inputs(self) -> dict[str, JsonValue]:
        return _object(self._call("GET", "inputs"))

    def advance(self, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        try:
            return _object(self._call("POST", "advance", inputs))
        except httpx.TransportError as error:
            raise SimulationOutcomeUnknown("BOPTEST did not confirm whether the step ran.") from error

    def stop(self) -> None:
        response = self.client.put(f"/stop/{self.session_id}")
        if response.status_code == httpx.codes.BAD_REQUEST:
            try:
                errors = _object(response.json()).get("errors")
            except ValueError:
                errors = None
            # The worker can end the session before the app shuts down.
            if (
                isinstance(errors, list) and len(errors) == 1 and isinstance(error := errors[0], dict)
                and (error.get("param"), error.get("value"), error.get("msg")) == (
                    "testid", self.session_id, f"Invalid testid: {self.session_id}",
                )
            ):
                return
        response.raise_for_status()


@contextmanager
def open_test(client: httpx.Client, testcase: str) -> Iterator[BoptestSession]:
    if not testcase or not all(char.isascii() and (char.isalnum() or char == "_") for char in testcase):
        raise ValueError("Use letters, numbers or underscores in the BOPTEST test case name.")
    selected = client.post(f"/testcases/{quote(testcase)}/select").raise_for_status()
    test_id = _object(selected.json()).get("testid")
    if not isinstance(test_id, str):
        raise TypeError("BOPTEST did not return a test ID.")
    session = BoptestSession(client, str(UUID(test_id)))
    try:
        yield session
    # Try to close the test after a caller failure or interruption.
    except BaseException as error:
        try:
            session.stop()
        except httpx.HTTPError:
            error.add_note("BOPTEST could not confirm that the test stopped.")
        raise
    else:
        session.stop()


def check_signals(
    signal_map: SignalMap, measurements: dict[str, JsonValue], inputs: dict[str, JsonValue]
) -> None:
    expected_measurements = {item.point for item in signal_map.measurements}
    expected_inputs = {name for item in signal_map.inputs for name in (item.point, item.activation_point)}
    if measurements.keys() != expected_measurements or inputs.keys() != expected_inputs:
        raise ValueError("BOPTEST points do not match the signal map.")
    for item in signal_map.measurements:
        if _object(measurements[item.point]).get("Unit") != item.unit:
            raise ValueError(f"BOPTEST has a different unit for {item.point}.")
    for control in signal_map.inputs:
        metadata = _object(inputs[control.point])
        if (metadata.get("Unit"), metadata.get("Minimum"), metadata.get("Maximum")) != (
            control.unit, control.min, control.max,
        ):
            raise ValueError(f"BOPTEST has a different unit or range for {control.point}.")
        if _object(inputs[control.activation_point]).get("Unit") is not None:
            raise ValueError(f"BOPTEST did not expose {control.activation_point} as a switch.")
