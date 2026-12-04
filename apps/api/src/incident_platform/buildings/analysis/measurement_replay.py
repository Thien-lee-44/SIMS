"""Compare building reading choices on saved or generated runs."""

import argparse
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, FiniteFloat, TypeAdapter

from incident_platform.buildings.analysis.measurement_likelihood import ReadingLikelihood
from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
    TemperaturePairCheck,
)
from incident_platform.buildings.analysis.source_readings import (
    SavedReading,
    SavedSourceReadings,
    SourceCheck,
    check_source_readings,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp


class _RunScore(TypedDict):
    run: str
    expected_source: str
    chosen_source: str | None
    is_right: bool
    is_wrong: bool
    is_unsure: bool
    seconds: int
    reads: int
    loss: float
    search_ms: float
    rooms_to_watch: list[str]
    missed_rooms: int
    extra_rooms: int
    outside_model: bool
    reading_order: list[str]


def compare_runs(
    search: MeasurementSearch,
    cases: list[tuple[str, str, tuple[float | None, ...], frozenset[str]]],
    likelihood: SourceCheck | None = None,
    *,
    checked_pairs: dict[str, TemperaturePairCheck] | None = None,
    saved_source_readings: Mapping[str, SavedSourceReadings] | None = None,
) -> dict[str, object]:
    """Compare reading plans using saved values only for the final source check."""
    if not cases or len({name for name, *_ in cases}) != len(cases):
        raise ValueError("Give each test run a distinct name.")
    if saved_source_readings is not None:
        if likelihood is None or saved_source_readings.keys() - {name for name, *_ in cases}:
            raise ValueError("Saved readings need known test runs and a source check.")
        known_choices = set(search.choices)
        for saved_run in saved_source_readings.values():
            saved_run.check(known_choices)
    reports: dict[str, object] = {}
    plans = [(method.value, method, False) for method in SearchMethod]
    if checked_pairs is not None:
        plans.append(("expected_loss_with_temperature_check", SearchMethod.EXPECTED_LOSS, True))
    for label, method, check_temperature in plans:
        start = perf_counter()
        model_loss, run_search = search.prepare(method)
        prepare_ms = (perf_counter() - start) * 1000
        rows: list[_RunScore] = []
        for name, source, values, affected in cases:
            if len(values) != len(search.choices):
                raise ValueError(f"Give one value per reading choice for {name}.")
            readings = dict(zip(search.choices, values, strict=True))
            start = perf_counter()
            pair = checked_pairs.get(name) if check_temperature and checked_pairs else None
            if pair is None:
                result = run_search(readings.__getitem__)
            else:
                result = search.run(method, readings.__getitem__, temperature_pair=pair)
            answer = result.source_class
            if likelihood is not None and not result.outside_model:
                saved = saved_source_readings.get(name) if saved_source_readings else None
                # The search and room watch use only readings returned during the search.
                source_values = saved.fill_missing(result.choices, readings) if saved else readings
                answer = check_source_readings(
                    result, source_values, likelihood, search.settings.unsure_cost,
                )
            elapsed_ms = (perf_counter() - start) * 1000
            seconds = result.choices[-1].second if result.choices else 0
            reads = sum(len(choice.points) for choice in result.choices)
            missed = len(affected - result.rooms_to_watch)
            extra = len(result.rooms_to_watch - affected)
            wrong = answer is not None and answer != source
            unsure = answer is None
            loss = (
                (search.settings.unsure_cost if unsure else float(wrong))
                + reads * search.settings.read_cost
                + seconds * search.settings.wait_cost_per_second
                + missed * search.settings.missed_room_cost
                + extra * search.settings.extra_room_cost
            )
            rows.append(
                {
                    "run": name,
                    "expected_source": source,
                    "chosen_source": answer,
                    "is_right": answer == source,
                    "is_wrong": wrong,
                    "is_unsure": unsure,
                    "seconds": seconds,
                    "reads": reads,
                    "loss": loss,
                    "search_ms": elapsed_ms,
                    "rooms_to_watch": sorted(result.rooms_to_watch),
                    "missed_rooms": missed,
                    "extra_rooms": extra,
                    "outside_model": result.outside_model,
                    "reading_order": [choice.name for choice in result.choices],
                }
            )
        reports[label] = {
            "model_expected_loss": None if check_temperature else model_loss,
            "prepare_ms": prepare_ms,
            "right": sum(row["is_right"] for row in rows),
            "wrong": sum(row["is_wrong"] for row in rows),
            "unsure": sum(row["is_unsure"] for row in rows),
            "outside_model": sum(row["outside_model"] for row in rows),
            "mean_seconds": fmean(row["seconds"] for row in rows),
            "mean_reads": fmean(row["reads"] for row in rows),
            "mean_loss": fmean(row["loss"] for row in rows),
            "mean_search_ms": fmean(row["search_ms"] for row in rows),
            "mean_missed_rooms": fmean(row["missed_rooms"] for row in rows),
            "mean_extra_rooms": fmean(row["extra_rooms"] for row in rows),
            "runs": rows,
        }
    return {"run_count": len(cases), "methods": reports}


class _PairInput(TypedDict):
    first_read: str
    reference_read: str
    difference_limits: tuple[float, float]
    first_read_limits: tuple[float, float]


class _AlertInput(TypedDict):
    first_read: str
    second: int
    first_value: float | None
    reference_value: float | None


def _read_checked_pairs(
    search: MeasurementSearch,
    inputs: list[_PairInput],
    alerts: dict[str, _AlertInput],
) -> dict[str, TemperaturePairCheck]:
    choices = {choice.name: choice for choice in search.choices}
    pairs: dict[str, TemperaturePairCheck] = {}
    for item in inputs:
        name, reference_name = item["first_read"], item["reference_read"]
        if name in pairs or name not in choices or reference_name not in choices:
            raise ValueError("Give each first reading one known reference reading.")
        pair = TemperaturePairCheck(
            choices[name], choices[reference_name], item["difference_limits"],
            item["first_read_limits"],
        )
        search.check_temperature_pair(pair)
        pairs[name] = pair
    checked: dict[str, TemperaturePairCheck] = {}
    for run, alert in alerts.items():
        alert_pair = pairs.get(alert["first_read"])
        if alert_pair is None:
            raise ValueError(f"Choose a known temperature pair for {run}.")
        if alert_pair.passes_alert_check(
            alert["second"], alert["first_value"], alert["reference_value"],
        ):
            checked[run] = alert_pair
    return checked


class _SavedReadingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    choice: str
    value: FiniteFloat
    received_at: UtcTimestamp
    available_at: UtcTimestamp


class _SavedSourceReadingsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    check_at: UtcTimestamp
    readings: list[_SavedReadingInput]


_SAVED_READINGS_INPUT = TypeAdapter(dict[str, _SavedSourceReadingsInput])


def _read_saved_source_readings(
    raw: object, choices: tuple[ReadingChoice, ...]
) -> dict[str, SavedSourceReadings]:
    named_choices = {choice.name: choice for choice in choices}
    result: dict[str, SavedSourceReadings] = {}
    for run_name, saved in _SAVED_READINGS_INPUT.validate_python(raw, strict=True).items():
        if any(reading.choice not in named_choices for reading in saved.readings):
            raise ValueError("Choose a known reading for the source check.")
        result[run_name] = SavedSourceReadings(
            check_at=datetime.fromisoformat(saved.check_at),
            readings=tuple(
                SavedReading(
                    choice=named_choices[reading.choice],
                    value=reading.value,
                    received_at=datetime.fromisoformat(reading.received_at),
                    available_at=datetime.fromisoformat(reading.available_at),
                )
                for reading in saved.readings
            ),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Reading choices, model paths and test runs")
    parser.add_argument("output", type=Path, help="Path for the saved comparison")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a different file for the results.")
    data = strict_json_loads(args.input.read_bytes())
    if not isinstance(data, dict):
        parser.error("Use a JSON object for the reading plan.")
    choices = tuple(
        ReadingChoice(item["name"], item["second"], tuple(item["points"]), tuple(item["cuts"]),
                      observed_second=item.get("observed_second"))
        for item in data["choices"]
    )
    runs = tuple(
        PossibleRun(
            item["source"],
            tuple(item["readings"]),
            tuple(frozenset(rooms) for rooms in item["rooms_by_step"]),
        )
        for item in data["possible_runs"]
    )
    cases = [
        (item["name"], item["source"], tuple(item["readings"]), frozenset(item["affected_rooms"]))
        for item in data["test_runs"]
    ]
    search = MeasurementSearch(choices, runs, SearchSettings(**data["settings"]))
    likelihood = (
        ReadingLikelihood(choices, runs, data["reading_errors"])
        if "reading_errors" in data
        else None
    )
    alerts = {item["name"]: item["temperature_alert"] for item in data["test_runs"]
              if "temperature_alert" in item}
    checked_pairs = None
    if "temperature_pairs" in data or alerts:
        checked_pairs = _read_checked_pairs(search, data.get("temperature_pairs", []), alerts)
    saved = (
        _read_saved_source_readings(data["saved_source_readings"], choices)
        if "saved_source_readings" in data else None
    )
    result = compare_runs(search, cases, likelihood, checked_pairs=checked_pairs, saved_source_readings=saved)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
