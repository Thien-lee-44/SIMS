import pytest
from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
    TemperaturePairCheck,
)

_LEFT_LOOK = ReadingChoice("left_room", 0, ("left_sensor",), (0.5,))
_RIGHT_LOOK = ReadingChoice("right_room", 20, ("right_sensor",), (0.5,))
_CENTER_LOOK = ReadingChoice("center_room", 0, ("center_sensor",), (0.5,))
_SETTINGS = SearchSettings(2, 20, 0.35, 0.02, 0.001)


def _path(source: str, readings: tuple[float, ...], *room_steps: str) -> PossibleRun:
    return PossibleRun(source, readings, tuple(frozenset((room,)) for room in room_steps))


def test_search_changes_the_next_reading_when_the_first_value_changes() -> None:
    choices = (_CENTER_LOOK, _LEFT_LOOK, _RIGHT_LOOK)
    runs = (
        _path("low_airflow", (0, 0, 0), "west"),
        _path("weak_cooling", (0, 1, 0), "west"),
        _path("sensor_bias", (1, 0, 0), "east"),
        _path("blocked_outlet", (1, 0, 1), "east"),
    )
    search = MeasurementSearch(choices, runs, _SETTINGS)
    left = search.run(SearchMethod.EXPECTED_LOSS, lambda _: 0.0)
    right = search.run(SearchMethod.EXPECTED_LOSS, lambda _: 1.0)
    _, read_with_plan = search.prepare(SearchMethod.EXPECTED_LOSS)
    assert read_with_plan(lambda _: 0.0) == left
    assert read_with_plan(lambda _: 1.0) == right
    assert left.choices == (_CENTER_LOOK, _LEFT_LOOK)
    assert right.choices == (_CENTER_LOOK, _RIGHT_LOOK)
    assert left.source_class == "low_airflow"
    assert right.source_class == "blocked_outlet"
    assert search.expected_loss(SearchMethod.EXPECTED_LOSS) < search.expected_loss(
        SearchMethod.FIXED_ORDER
    )


def test_equal_readings_keep_the_source_unknown_and_keep_rooms_between_steps() -> None:
    runs = (
        _path("weak_cooling", (0,), "west", "center", "west"),
        _path("sensor_bias", (0,), "east"),
    )
    search = MeasurementSearch((_LEFT_LOOK,), runs, _SETTINGS)
    result = search.run(SearchMethod.EXPECTED_LOSS, lambda _: 0.0)
    assert result.choices == ()
    assert result.source_class is None
    assert result.rooms_to_watch == {"west", "center", "east"}


def test_missing_reading_does_not_remove_rooms() -> None:
    runs = (_path("weak_cooling", (0,), "west"), _path("sensor_bias", (1,), "east"))
    search = MeasurementSearch((_LEFT_LOOK,), runs, _SETTINGS)
    result = search.run(SearchMethod.EXPECTED_LOSS, lambda _: None)
    assert result.choices == (_LEFT_LOOK,)
    assert result.source_class is None
    assert result.rooms_to_watch == {"west", "east"}


def test_search_does_not_reuse_the_same_sensor_reading_after_checking_a_pair() -> None:
    pair = ReadingChoice("temperature_gap", 0, ("left_sensor", "other_sensor"), (0.5,))
    runs = (
        _path("weak_cooling", (0, 0), "west"),
        _path("sensor_bias", (0, 1), "east"),
        _path("low_airflow", (1, 0), "center"),
    )
    search = MeasurementSearch((pair, _LEFT_LOOK), runs, SearchSettings(3, 0, 0.35, 0.02, 0.0))
    result = search.run(SearchMethod.FIXED_ORDER, lambda _: 0.0)
    assert result.choices == (pair,)
    assert result.source_class is None


def test_reading_outside_all_possible_paths_keeps_a_broad_watch_area() -> None:
    choice = ReadingChoice("room_temperature", 0, ("left_sensor",), (0.5, 1.5))
    runs = (_path("weak_cooling", (0,), "west"), _path("sensor_bias", (1,), "east"))
    search = MeasurementSearch((choice,), runs, _SETTINGS)
    result = search.run(SearchMethod.FIXED_ORDER, lambda _: 2.0)
    assert result.source_class is None
    assert result.outside_model
    assert result.rooms_to_watch == {"west", "east"}


def test_search_skips_a_reading_when_the_channel_cannot_report() -> None:
    runs = (_path("weak_cooling", (0,), "west"), _path("sensor_bias", (1,), "east"))
    settings = SearchSettings(1, 0, 0.35, 0.02, 0.0, missing_read_chance=1.0)
    search = MeasurementSearch((_LEFT_LOOK,), runs, settings)
    result = search.run(SearchMethod.EXPECTED_LOSS, lambda _: 0.0)
    assert result.choices == ()
    assert result.source_class is None
    assert search.expected_loss(SearchMethod.EXPECTED_LOSS) == settings.unsure_cost


def test_search_does_not_name_a_source_at_the_cutoff() -> None:
    runs = tuple(_path("normal", (0.0,), "west") for _ in range(4)) + (
        _path("weak_cooling", (0.0,), "east"),
    )
    settings = SearchSettings(1, 0, 0.2, 0.01, 0.0)
    search = MeasurementSearch((_LEFT_LOOK,), runs, settings)
    assert search.run(SearchMethod.EXPECTED_LOSS, lambda _: 0.0).source_class is None


def test_room_cost_can_make_a_reading_worth_taking() -> None:
    runs = (_path("weak_cooling", (0.0,), "west"), _path("weak_cooling", (1.0,), "east"))
    settings = SearchSettings(1, 0, 0.25, 0.01, 0.0, missed_room_cost=1, extra_room_cost=0.1)
    search = MeasurementSearch((_LEFT_LOOK,), runs, settings)
    result = search.run(SearchMethod.EXPECTED_LOSS, lambda _: 1.0)
    assert result.choices == (_LEFT_LOOK,)
    assert result.rooms_to_watch == {"east"}


def test_entropy_per_second_prefers_the_earlier_equal_reading() -> None:
    runs = (_path("weak_cooling", (0, 0), "west"), _path("sensor_bias", (1, 1), "east"))
    settings = SearchSettings(1, 20, 0.35, 0.02, 0.0)
    search = MeasurementSearch((_RIGHT_LOOK, _LEFT_LOOK), runs, settings)
    result = search.run(SearchMethod.ENTROPY_PER_SECOND, lambda _: 1.0)
    assert result.choices == (_LEFT_LOOK,)
    assert result.source_class == "sensor_bias"


def test_class_pair_cut_prefers_a_reading_that_separates_sources() -> None:
    runs = (
        _path("weak_cooling", (0, 0), "west"),
        _path("sensor_bias", (0, 1), "east"),
        _path("weak_cooling", (1, 0), "west"),
        _path("sensor_bias", (1, 1), "east"),
    )
    search = MeasurementSearch(
        (_CENTER_LOOK, _RIGHT_LOOK), runs, SearchSettings(1, 20, 0.35, 0.02, 0.0)
    )
    result = search.run(SearchMethod.CLASS_PAIR_CUT, lambda _: 1.0)
    assert result.choices == (_RIGHT_LOOK,)
    assert result.source_class == "sensor_bias"


def test_first_pair_uses_two_reads_even_when_one_point_does_not_report() -> None:
    pair = ReadingChoice("temperature_gap", 0, ("left_sensor", "other_sensor"), (0.5,))
    runs = (_path("weak_cooling", (0, 0), "west"), _path("sensor_bias", (1, 1), "east"))
    search = MeasurementSearch(
        (_LEFT_LOOK, pair),
        runs,
        SearchSettings(2, 0, 0.35, 0.02, 0.0, first_read_name=pair.name),
    )
    for method in SearchMethod:
        result = search.run(method, lambda _: None)
        assert result.choices == (pair,)
        assert result.source_class is None



def test_checks_a_second_temperature_point_after_an_unusual_repeat() -> None:
    first = ReadingChoice("room_temperature", 0, ("thermometer",), (0.5,))
    reference = ReadingChoice("room_reference_temperature", 0, ("reference",), (0.5,))
    later = ReadingChoice("later_room_temperature", 20, first.points, (0.5,))
    pair = TemperaturePairCheck(first, reference, (-0.2, 0.2), (-0.2, 0.2))
    search = MeasurementSearch(
        (first, reference, later),
        (
            _path("sensor_error", (1.0, 0.0, 1.0), "room"),
            _path("room_heating", (1.0, 1.0, 1.0), "room"),
            _path("normal", (0.0, 0.0, 0.0), "room"),
        ),
        _SETTINGS,
    )
    assert pair.passes_alert_check(-10, 1.0, 0.0)
    assert not pair.passes_alert_check(-10, 1.0, 1.0)
    assert not pair.passes_alert_check(-10, 1.0, None)
    assert pair.next_read([first], 0.0) is None
    assert pair.next_read([first], None) is None
    result = search.run(
        SearchMethod.EXPECTED_LOSS, {first: 1.0, reference: 0.0, later: 1.0}.__getitem__,
        temperature_pair=pair,
    )
    assert result.choices == (first, reference)
    assert result.source_class == "sensor_error"


def test_comparison_read_stays_within_the_read_budget() -> None:
    first = ReadingChoice("first_point", 0, ("first",), (5.0,))
    other = ReadingChoice("other_point", 0, ("other",), (5.0,))
    runs = (
        PossibleRun("source_a", (0.0, 0.0), (frozenset(),)),
        PossibleRun("source_b", (10.0, 10.0), (frozenset(),)),
    )
    for limit in (1, 2):
        search = MeasurementSearch(
            (first, other), runs, SearchSettings(limit, 0, 0.25, 0.01, 0.0,
                                                first_read_name=first.name),
        )
        values = {first: 0.0, other: 10.0}
        result = search.run(
            SearchMethod.EXPECTED_LOSS, values.get,
            comparison_reads=((first, other), (other, first)),
        )
        assert len(result.choices) == limit
        assert result.outside_model is (limit == 2)
        assert result.source_class == ("source_a" if limit == 1 else None)


def test_comparison_read_rejects_another_observation_time() -> None:
    first = ReadingChoice("first_point", 0, ("first",), (5.0,))
    later = ReadingChoice("later_point", 300, ("other",), (5.0,))
    search = MeasurementSearch(
        (first, later), (PossibleRun("source", (0.0, 0.0), (frozenset(),)),),
        SearchSettings(2, 300, 0.25, 0.01, 0.0),
    )
    with pytest.raises(ValueError, match="same time"):
        search.run(SearchMethod.EXPECTED_LOSS, lambda _: 0.0,
                   comparison_reads=((first, later),))
