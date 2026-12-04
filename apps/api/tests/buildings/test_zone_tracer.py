"""Conservation checks for an educational tracer, not a fire validation."""
from math import exp

import pytest

from incident_platform.buildings.simulation.zone_tracer import (
    CO_MOLAR_MASS_KG_MOL,
    TracerConditions,
    ZoneTracer,
)


def test_zero_source_decays_to_background_with_nonnegative_concentration():
    conditions = TracerConditions(135, 0.15, initial_ppm=12, background_ppm=0.4)
    tracer = ZoneTracer(conditions)
    assert tracer.advance(600, 0) == pytest.approx(0.4 + 11.6 * exp(-0.15 / 135 * 600))
    assert 0.4 < tracer.ppm < 12


def test_zero_exchange_conserves_existing_mass_and_accumulates_only_source():
    conditions = TracerConditions(135, 0)
    tracer = ZoneTracer(conditions)
    initial_mass = tracer.mass_kg
    tracer.advance(100, 0)
    assert tracer.mass_kg == initial_mass
    tracer.advance(40, 0.0005)
    assert tracer.mass_kg == pytest.approx(initial_mass + 40 * 0.0005 * CO_MOLAR_MASS_KG_MOL)
    assert tracer.net_removed_moles == pytest.approx(0, abs=1e-14)


def test_mass_balance_and_ppm_conversion_with_exchange():
    conditions = TracerConditions(135, 135 * 0.5 / 3600)
    tracer = ZoneTracer(conditions)
    initial_moles = tracer.mass_kg / CO_MOLAR_MASS_KG_MOL
    for source in (0.0005, 0, 0.0002, 0.001):
        tracer.advance(20, source)
        assert tracer.ppm >= 0
    assert tracer.mass_kg / CO_MOLAR_MASS_KG_MOL == pytest.approx(
        initial_moles + tracer.added_moles - tracer.net_removed_moles)
    assert tracer.ppm == pytest.approx(tracer.mass_kg / CO_MOLAR_MASS_KG_MOL / conditions.air_moles * 1e6)


def test_split_steps_have_same_result_and_invalid_inputs_fail():
    a = ZoneTracer(TracerConditions(100, 0.1))
    b = ZoneTracer(a.conditions)
    a.advance(10, 0.0005)
    for _ in range(10): b.advance(1, 0.0005)
    assert a.ppm == pytest.approx(b.ppm)
    for duration, source in [(-1, 0), (1, -1), (float("nan"), 0)]:
        with pytest.raises(ValueError): a.advance(duration, source)
    with pytest.raises(ValueError): TracerConditions(0, 1)
