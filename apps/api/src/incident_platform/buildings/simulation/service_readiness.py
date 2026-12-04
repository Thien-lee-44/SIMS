"""Wait for the simulation service to answer over HTTP."""

from http import HTTPStatus
from time import monotonic, sleep

import httpx

from incident_platform.buildings.simulation.boptest import loopback_url
from incident_platform.buildings.simulation.network_access import checked_simulator_url


def wait_for_simulation(address: str, *, timeout_seconds: float = 60.0,
                        trusted_host: str | None = None) -> None:
    url = checked_simulator_url(address, trusted_host) if trusted_host else loopback_url(address)
    if timeout_seconds <= 0:
        raise ValueError("Choose a positive wait for the simulation service.")
    end = monotonic() + timeout_seconds
    with httpx.Client(base_url=url, trust_env=False, follow_redirects=False) as client:
        while (remaining := end - monotonic()) > 0:
            try:
                reply = client.get("/testcases", timeout=min(10.0, remaining))
            except httpx.TransportError:
                reply = None
            if reply is not None and reply.status_code == HTTPStatus.OK:
                return
            sleep(min(0.5, max(0.0, end - monotonic())))
    raise ValueError("The simulation service did not answer in time. Check its address and status.")
