"""Check the generated model through a BOPTEST service on this machine."""

from math import fsum, isclose

import httpx
from pydantic import JsonValue

from incident_platform.buildings.simulation.boptest import check_signals, open_test, read_number
from incident_platform.buildings.simulation.signal_map import AIRFLOW, FAN_HEALTH, SignalMap


def check_boptest(
    client: httpx.Client, testcase: str, signal_map: SignalMap,
) -> dict[str, JsonValue]:
    """Start one test, validate its points and stop it after the check."""
    with open_test(client, testcase) as session:
        initial = session.initialize()
        step = session.step_seconds()
        baseline = session.advance({})
        check_signals(signal_map, session.measurements(), session.inputs())
        fan = next((item for item in signal_map.inputs if item.quantity == FAN_HEALTH), None)
        airflow = tuple(item.point for item in signal_map.measurements if item.quantity == AIRFLOW)
        if fan is None or not airflow or fan.max == fan.min:
            raise ValueError("The model check needs a fan input and a measured airflow.")
        for sequence, sample in enumerate((initial, baseline)):
            _check_sample(signal_map, step, sequence, sample)
        fan_setting = (fan.min + fan.max) / 2
        changed = session.advance({fan.point: fan_setting, fan.activation_point: True})
        _check_sample(signal_map, step, 2, changed)
        if not 0 <= fsum(read_number(changed, point) for point in airflow) < fsum(
            read_number(baseline, point) for point in airflow
        ):
            raise ValueError("Airflow did not fall when the simulated fan was slowed.")
    return {
        "building_hash": signal_map.building_hash, "testcase": testcase,
        "step_seconds": step, "initial": initial, "first_step": baseline,
        "fan_step": changed, "stopped": True,
    }


def _check_sample(
    signal_map: SignalMap, step: float, sequence: int, sample: dict[str, JsonValue]
) -> None:
    if step <= 0 or not isclose(read_number(sample, "time"), step * sequence):
        raise ValueError("BOPTEST returned an unexpected simulation time.")
    for point in signal_map.measurements:
        read_number(sample, point.point)
