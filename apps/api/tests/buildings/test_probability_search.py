from incident_platform.buildings.analysis.measurement_search import (
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
)
from incident_platform.buildings.analysis.probability_search import ProbabilityReadingSearch


def paired_search():
    first = ReadingChoice("temperature", 0, ("first",), (300.5, 303.5, 306.5), 900)
    other = ReadingChoice("reference", 0, ("other",), (300.5,), 900)
    runs = tuple(PossibleRun(source, values, (frozenset({"room"}),)) for source, values in [
        ("shared_temperature", (300.0, 300.0)), ("shared_temperature", (301.0, 301.0)),
        ("separate_temperature", (306.0, 300.0)), ("separate_temperature", (307.0, 301.0)),
    ])
    search = ProbabilityReadingSearch(
        (first, other), runs, SearchSettings(4, 0, 0.25, 0.015, 0.00006),
        {"temperature": 0.7, "reference": 0.7},
    )
    return search, first, other


def test_same_room_pair_uses_continuous_values_between_path_bins():
    search, first, other = paired_search()
    values = {first: 300.4, other: 300.6}
    result = search.run(SearchMethod.ENTROPY_PER_SECOND, values.get,
                        comparison_reads=((first, other), (other, first)))
    assert result.source_class == "shared_temperature"
    assert not result.outside_model
    assert result.choices == (first, other)


def test_separate_temperature_requires_both_values_and_keeps_budget():
    search, first, other = paired_search()
    values = {first: 306.4, other: 300.6}
    result = search.run(SearchMethod.ENTROPY_PER_SECOND, values.get,
                        comparison_reads=((first, other), (other, first)))
    assert result.source_class == "separate_temperature"
    assert sum(len(choice.points) for choice in result.choices) == 2
    assert not result.outside_model


def test_missing_or_unsupported_values_do_not_become_a_normal_source():
    search, first, other = paired_search()
    missing = search.run(SearchMethod.ENTROPY_PER_SECOND, lambda _: None)
    assert missing.source_class is None and not missing.outside_model
    outside = search.run(SearchMethod.ENTROPY_PER_SECOND, {first: 330.0, other: 300.0}.get)
    assert outside.source_class is None and outside.outside_model


def test_samples_of_one_sensor_at_different_times_remain_separate_reads():
    first = ReadingChoice("earlier", 0, ("sensor",), (0.5,), 0)
    later = ReadingChoice("later", 0, ("sensor",), (0.5,), 900)
    runs = tuple(PossibleRun(source, values, ()) for source, values in [
        ("first_source", (0.0, 0.0)), ("other_source", (0.0, 1.0)),
        ("third_source", (1.0, 0.0)),
    ])
    search = ProbabilityReadingSearch((first, later), runs, SearchSettings(2, 0, 0.25, 0, 0),
                                      {"earlier": 0.1, "later": 0.1})
    result = search.run(SearchMethod.ENTROPY_PER_SECOND, {first: 0.0, later: 0.0}.get)
    assert result.choices == (first, later)
    assert result.source_class == "first_source"
    assert not result.outside_model

def test_declared_source_prior_is_not_changed_by_duplicate_calibration_paths():
    from incident_platform.buildings.analysis.measurement_likelihood import ReadingLikelihood

    choice = ReadingChoice("physical", 0, ("sensor",), (0.5,), 0)
    a = PossibleRun("candidate_a", (0.0,), ())
    b = PossibleRun("candidate_b", (0.0,), ())
    priors = {"candidate_a": 0.5, "candidate_b": 0.5}
    for runs in ((a, b), (a,) * 10 + (b,)):
        checker = ReadingLikelihood((choice,), runs, {"physical": 1.0}, source_priors=priors)
        assert checker.find_source((choice,), {choice: 0.0}, 0.25) is None
