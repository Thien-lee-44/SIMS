import json
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest

from incident_platform.buildings.analysis import measurement_replay
from incident_platform.buildings.analysis.measurement_replay import compare_runs
from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
)
from incident_platform.buildings.analysis.source_readings import (
    SavedReading,
    SavedSourceReadings,
)

_FIRST = ReadingChoice("room_temperature", 0, ("room_sensor",), (0.5,))
_LATER = ReadingChoice("later_temperature", 20, ("room_sensor",), (0.5,))
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_COOLING = "weak_cooling"
_SENSOR = "sensor_bias"


class _PickSourceFromFirstReading:
    def find_source(
        self,
        choices: tuple[ReadingChoice, ...],
        readings: Mapping[ReadingChoice, float | None],
        unsure_cost: float,
    ) -> str | None:
        first = readings.get(_FIRST)
        if _FIRST not in choices or first is None:
            return None
        return _COOLING if first < 0.5 else _SENSOR


def _find_fixed_result(report: dict[str, object]) -> dict[str, object]:
    methods = cast(dict[str, dict[str, object]], report["methods"])
    rows = cast(list[dict[str, object]], methods[SearchMethod.FIXED_ORDER]["runs"])
    return rows[0]


def test_saved_value_changes_only_the_source_check() -> None:
    paths = (
        PossibleRun(_COOLING, (0.0, 0.0), (frozenset({"west_room"}),)),
        PossibleRun(_SENSOR, (1.0, 1.0), (frozenset({"east_room"}),)),
    )
    settings = SearchSettings(1, 20, 0.35, 0.02, 0.001, first_read_name=_FIRST.name)
    search = MeasurementSearch((_FIRST, _LATER), paths, settings)
    cases = [("cooling_case", _COOLING, (None, None), frozenset({"west_room"}))]
    source_check = _PickSourceFromFirstReading()
    before = _find_fixed_result(compare_runs(search, cases, source_check))
    saved = SavedSourceReadings(_NOW, (SavedReading(_FIRST, 0.0, _NOW, _NOW),))
    after = _find_fixed_result(
        compare_runs(search, cases, source_check, saved_source_readings={"cooling_case": saved})
    )
    assert before["chosen_source"] is None
    assert after["chosen_source"] == _COOLING
    for key in ("reading_order", "reads", "seconds", "rooms_to_watch", "missed_rooms", "extra_rooms"):
        assert after[key] == before[key]


@pytest.mark.parametrize(
    ("reading", "chosen", "returned", "expected"),
    [
        (SavedReading(_FIRST, 1.0, _NOW, _NOW), (_FIRST,), None, {_FIRST: 1.0}),
        (SavedReading(_FIRST, 1.0, _NOW, _NOW), (_FIRST,), 0.0, {_FIRST: 0.0}),
        (SavedReading(_LATER, 1.0, _NOW, _NOW), (_FIRST,), None, {_FIRST: None}),
        (
            SavedReading(_FIRST, 1.0, _NOW, _NOW + timedelta(seconds=1)),
            (_FIRST,),
            None,
            {_FIRST: None},
        ),
    ],
)
def test_only_the_missing_choice_already_in_store_is_used(
    reading: SavedReading,
    chosen: tuple[ReadingChoice, ...],
    returned: float | None,
    expected: dict[ReadingChoice, float | None],
) -> None:
    saved = SavedSourceReadings(_NOW, (reading,))
    saved.check({_FIRST, _LATER})
    assert saved.fill_missing(chosen, {_FIRST: returned, _LATER: None}) == expected


def test_saved_reading_cannot_be_available_before_it_is_received() -> None:
    saved = SavedSourceReadings(
        _NOW, (SavedReading(_FIRST, 1.0, _NOW + timedelta(seconds=1), _NOW),)
    )
    with pytest.raises(ValueError, match="before it is received"):
        saved.check({_FIRST})


def test_replay_command_checks_saved_readings_without_changing_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = {
        "choices": [{"name": _FIRST.name, "second": _FIRST.second, "points": list(_FIRST.points),
                     "cuts": list(_FIRST.cuts)}],
        "possible_runs": [
            {"source": _COOLING, "readings": [0.0], "rooms_by_step": [["west_room"]]},
            {"source": _SENSOR, "readings": [1.0], "rooms_by_step": [["east_room"]]},
        ],
        "test_runs": [
            {"name": "cooling_case", "source": _COOLING, "readings": [None],
             "affected_rooms": ["west_room"]},
        ],
        "settings": {
            "read_limit": 1, "last_second": 20, "unsure_cost": 0.35, "read_cost": 0.02,
            "wait_cost_per_second": 0.001, "first_read_name": _FIRST.name,
        },
        "reading_errors": {_FIRST.name: 0.1},
    }
    input_path = tmp_path / "reading_plan.json"
    output_path = tmp_path / "source_check.json"
    monkeypatch.setattr(sys, "argv", ["measurement_replay", str(input_path), str(output_path)])
    monkeypatch.setattr(measurement_replay, "ReadingLikelihood", lambda *_: _PickSourceFromFirstReading())

    def run_plan(document: dict[str, object]) -> dict[str, object]:
        input_path.write_text(json.dumps(document), encoding="utf-8")
        measurement_replay.main()
        return _find_fixed_result(json.loads(output_path.read_text(encoding="utf-8")))

    before = run_plan(data)
    report_time = _NOW.isoformat()
    reading = {"choice": _FIRST.name, "value": 0, "received_at": report_time, "available_at": report_time}
    saved = {"cooling_case": {"check_at": report_time, "readings": [reading]}}
    after = run_plan({**data, "saved_source_readings": saved})
    assert before["chosen_source"] is None
    assert after["chosen_source"] == _COOLING
    for key in ("reading_order", "reads", "seconds", "rooms_to_watch"):
        assert after[key] == before[key]

    reading["available_at"] = (_NOW + timedelta(seconds=1)).isoformat()
    assert run_plan({**data, "saved_source_readings": saved})["chosen_source"] is None
    with pytest.raises(ValueError, match="valid dictionary"):
        run_plan({**data, "saved_source_readings": None})
    reading["available_at"] = "2026-01-01T00:00:00"
    with pytest.raises(ValueError, match="timezone-qualified"):
        run_plan({**data, "saved_source_readings": saved})
