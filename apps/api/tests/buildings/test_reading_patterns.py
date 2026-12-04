from dataclasses import replace

import pytest

from incident_platform.buildings.analysis.measurement_search import PossibleRun, ReadingChoice
from incident_platform.buildings.analysis.reading_patterns import compare_reading_patterns
from incident_platform.buildings.simulation.observations import ReadingKind


def data():
    choices = tuple(ReadingChoice(name, 0, (name,), (), 30) for name in
                    ("first_probe", "second_probe", "other_room_probe", "branch_flow", "other_flow"))
    choices += (ReadingChoice("paired_temperature", 0, ("first_probe", "second_probe"), (), 30),)
    kinds = {name: ReadingKind.TEMPERATURE for name in ("first_probe", "second_probe", "other_room_probe")}
    kinds.update({name: ReadingKind.AIRFLOW for name in ("branch_flow", "other_flow")})
    rows = (
        PossibleRun("healthy", (0, 0, 0, 0, 0, 0), (frozenset(),)),
        PossibleRun("air_supply", (2, 2, 0, -0.2, 0, 0), (frozenset({"room"}),)),
        PossibleRun("cooling", (2, 2, 0.7, 0, 0, 0), (frozenset({"room"}),)),
        PossibleRun("probe_disagreement", (0, -1, 0, 0, 0, 1), (frozenset({"room"}),)),
    )
    errors = {choice.name: 0.05 for choice in choices}
    return choices, rows, kinds, errors


@pytest.mark.parametrize("bias", [-7.5, -0.35, 0.6, 5.2])
@pytest.mark.parametrize("probe", [0, 1])
def test_paired_pattern_does_not_depend_on_probe_order_or_bias_direction(bias, probe):
    choices, rows, kinds, errors = data()
    actual = [0.0] * len(choices)
    actual[probe] = bias
    actual[-1] = actual[0] - actual[1]
    patterns = compare_reading_patterns(choices, rows, errors, dict(zip(choices, actual, strict=True)), kinds)
    expected = next(run for run in patterns.runs if run.source_class == "probe_disagreement")
    assert tuple(patterns.values.values()) == expected.readings
    assert all(len(choice.points) == 2 for choice in patterns.choices if "paired" in choice.name)
    for pattern in patterns.patterns:
        residuals = tuple(actual[index] for index in pattern.indices)
        assert patterns.value(pattern.choice, residuals) == patterns.values[pattern.choice]


@pytest.mark.parametrize("temperature_scale,flow_scale", [(0.03, 0.4), (2.4, 3.7)])
def test_quantities_scale_separately_without_changing_their_spatial_pattern(temperature_scale, flow_scale):
    choices, rows, kinds, errors = data()
    actual = (2 * temperature_scale, 2 * temperature_scale, 0, -0.2 * flow_scale, 0, 0)
    patterns = compare_reading_patterns(choices, rows, errors, dict(zip(choices, actual, strict=True)), kinds)
    expected = next(run for run in patterns.runs if run.source_class == "air_supply")
    assert tuple(patterns.values.values()) == expected.readings


def test_common_temperature_change_is_not_a_probe_disagreement():
    choices, rows, kinds, errors = data()
    values = (0.8, 0.8, 0.28, 0, 0, 0)
    patterns = compare_reading_patterns(choices, rows, errors, dict(zip(choices, values, strict=True)), kinds)
    expected = next(run for run in patterns.runs if run.source_class == "cooling")
    assert tuple(patterns.values.values()) == pytest.approx(expected.readings)
    disagreement = next(run for run in patterns.runs if run.source_class == "probe_disagreement")
    assert tuple(patterns.values.values()) != disagreement.readings


def test_conflicting_pair_and_common_change_does_not_match_a_single_calibration_path():
    choices, rows, kinds, errors = data()
    values = (3.0, 1.0, 0, 0, 0, 2.0)
    patterns = compare_reading_patterns(choices, rows, errors, dict(zip(choices, values, strict=True)), kinds)
    assert all(tuple(patterns.values.values()) != run.readings for run in patterns.runs)


def test_one_channel_keeps_magnitude_and_ambiguous_calibration_stays_ambiguous():
    choices, rows, kinds, errors = data()
    choice = choices[0]
    single = tuple(replace(run, readings=(run.readings[0],)) for run in rows)
    patterns = compare_reading_patterns((choice,), single, errors, {choice: 0.1}, kinds)
    assert tuple(patterns.values.values()) == (0.1,)
    assert [run.readings for run in patterns.runs] == [run.readings for run in single]
