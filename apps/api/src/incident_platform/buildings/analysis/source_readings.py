"""Use readings from the saved report to check the source after a search."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from typing import Annotated, Protocol

from pydantic import Field, JsonValue, StrictInt

from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    ReadingChoice,
    SearchMethod,
    SearchResult,
    TemperaturePairCheck,
)
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.reports.incident_context import ReportBuildingContext, TimedReading
from incident_platform.buildings.simulation.observations import PointReading
from incident_platform.contracts.fields import StableId, StateVersion

MAX_SOURCE_READ_POINTS = 6
MAX_SOURCE_WAIT_SECONDS = 600


class SourceCheck(Protocol):
    def find_source(
        self,
        choices: tuple[ReadingChoice, ...],
        readings: Mapping[ReadingChoice, float | None],
        unsure_cost: float,
    ) -> str | None: ...


def fill_missing_readings(
    choices: tuple[ReadingChoice, ...],
    readings: Mapping[ReadingChoice, float | None],
    read_saved: Callable[[ReadingChoice], float | None],
) -> dict[ReadingChoice, float | None]:
    values = {choice: readings[choice] for choice in choices}
    for choice, value in values.items():
        if value is None:
            values[choice] = read_saved(choice)
    return values


def check_source_readings(
    search: SearchResult,
    values: Mapping[ReadingChoice, float | None],
    checker: SourceCheck,
    unsure_cost: float,
) -> str | None:
    if search.outside_model:
        return None
    return checker.find_source(search.choices, values, unsure_cost)


@dataclass(frozen=True, slots=True)
class SavedReading:
    """A value and when the experiment made it visible to the reader."""

    choice: ReadingChoice
    value: float
    received_at: datetime
    available_at: datetime


@dataclass(frozen=True, slots=True)
class SavedSourceReadings:
    """Saved readings with an explicit visibility time from an experiment."""

    check_at: datetime
    readings: tuple[SavedReading, ...]

    def check(self, known_choices: set[ReadingChoice]) -> None:
        if self.check_at.utcoffset() is None:
            raise ValueError("Give the source check time with a time zone.")
        seen: set[ReadingChoice] = set()
        for reading in self.readings:
            if reading.choice not in known_choices or reading.choice in seen:
                raise ValueError("Give at most one saved value for each known reading choice.")
            if not isfinite(reading.value):
                raise ValueError("Give a finite saved reading value.")
            if reading.received_at.utcoffset() is None or reading.available_at.utcoffset() is None:
                raise ValueError("Give both saved reading times with a time zone.")
            if reading.available_at.astimezone(UTC) < reading.received_at.astimezone(UTC):
                raise ValueError("A reading cannot be available before it is received.")
            seen.add(reading.choice)

    def fill_missing(
        self,
        chosen: tuple[ReadingChoice, ...],
        readings: Mapping[ReadingChoice, float | None],
    ) -> dict[ReadingChoice, float | None]:
        check_at = self.check_at.astimezone(UTC)
        visible = {
            item.choice: item.value for item in self.readings
            if item.available_at.astimezone(UTC) <= check_at
        }
        return fill_missing_readings(chosen, readings, visible.get)


class SourceAssessmentResult(DesignRecord):
    source: StableId | None
    reading_order: tuple[StableId, ...]
    reads: Annotated[StrictInt, Field(ge=0)]
    observation_decisions: dict[str, JsonValue] | None = None
    rooms_to_watch: tuple[StableId, ...]
    recovered_reads: tuple[StableId, ...]
    outside_model: bool
    selected_readings: tuple[TimedReading, ...] = ()
    calibration_checksum: BuildingHash | None = None
    saved_readings_checked: Annotated[StrictInt, Field(ge=0)] = 0
    reference_run_id: StableId | None = None
    reference_checksum: BuildingHash | None = None
    reference_readings: tuple[TimedReading, ...] = ()
    assessment_readings: tuple[TimedReading, ...] = ()
    assessment_reference_readings: tuple[TimedReading, ...] = ()
    reference_matches_history: bool | None = None


class SavedSourceAssessment(DesignRecord):
    execution_id: StableId
    incident_id: StableId
    trace_id: StableId
    state_version: StateVersion
    report_id: StableId
    building_run_id: StableId
    report_context_checksum: BuildingHash
    result: SourceAssessmentResult


class SourceAssessmentStore(Protocol):
    async def save(self, record: SavedSourceAssessment) -> None: ...

    async def read(self, incident_id: str, execution_id: str) -> SavedSourceAssessment | None: ...


@dataclass(frozen=True, slots=True)
class SourceReadingPlan:
    """A reading plan and the values returned for this building run and report."""

    search: MeasurementSearch
    method: SearchMethod
    first_second: int
    building_run_id: str
    report_id: str
    model_checksum: str
    signal_map_checksum: str
    returned_values: Mapping[ReadingChoice, float | None]
    checker: SourceCheck
    make_value: Callable[[ReadingChoice, tuple[PointReading, ...]], float | None]
    temperature_pair: TemperaturePairCheck | None = None
    calibration_checksum: str | None = None
    extra_read_limit: int = 0
    comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = ()
    saved_history: tuple[TimedReading, ...] | None = None
    reference_history: tuple[TimedReading, ...] = ()
    reference_run_id: str | None = None
    reference_checksum: str | None = None
    assessment_choices: tuple[ReadingChoice, ...] = ()
    reference_matches_history: bool | None = None


def assess_source_readings(
    plan: SourceReadingPlan, report_id: str, context: ReportBuildingContext,
) -> SourceAssessmentResult | None:
    if (plan.report_id, plan.building_run_id, plan.model_checksum, plan.signal_map_checksum) != (
        report_id, context.run.run_id, context.run.model_checksum, context.run.signal_map_checksum,
    ):
        return None
    if type(plan.first_second) is not int or plan.first_second < 0:
        raise ValueError("Start the reading plan at a valid simulation second.")
    if not 0 <= plan.extra_read_limit <= 2 or plan.search.settings.read_limit + plan.extra_read_limit > MAX_SOURCE_READ_POINTS:
        raise ValueError("The reading plan can ask for at most six points.")
    if plan.search.settings.last_second > MAX_SOURCE_WAIT_SECONDS:
        raise ValueError("The reading plan must finish within ten minutes.")

    through = context.through_simulation_second
    if (
        through is None or plan.first_second > through
        or plan.first_second % context.run.step_seconds
        or not any(item.simulation_second == plan.first_second for item in (plan.saved_history if plan.saved_history is not None else context.history))
    ):
        return None

    if plan.saved_history is not None:
        context = with_saved_source_history(context, plan.saved_history)
    received = dict(plan.returned_values)
    allowed_identity = {(path.point, path.entity_id) for path in context.paths}
    allowed_points = {point for point, _ in allowed_identity}
    if any(not allowed_points.issuperset(choice.points) for choice in plan.search.choices):
        return None
    if received.keys() - set(plan.search.choices):
        raise ValueError("Use the reading choices for this building plan.")
    read_saved = _read_saved_values(plan, context)
    returned: dict[ReadingChoice, float | None] = {}

    def read_returned(choice: ReadingChoice) -> float | None:
        value = received.get(choice)
        if value is not None and value != read_saved(choice):
            raise ValueError("The returned value must match the saved report point and time.")
        returned[choice] = value
        return value

    result = plan.search.run(
        plan.method, read_returned, temperature_pair=plan.temperature_pair,
        comparison_reads=plan.comparison_reads,
    )
    if result.outside_model:
        values = returned
    else:
        values = fill_missing_readings(result.choices, returned, read_saved)
    source = None
    if any(value is not None for value in values.values()):
        source = check_source_readings(result, values, plan.checker, plan.search.settings.unsure_cost)
    if (
        source is None and not result.outside_model and plan.extra_read_limit
        and sum(len(choice.points) for choice in result.choices) == plan.search.settings.read_limit
    ):
        earlier_rooms = result.rooms_to_watch
        result = plan.search.continue_run(
            plan.method, read_returned,
            tuple((choice, returned[choice]) for choice in result.choices),
            extra_reads=plan.extra_read_limit, comparison_reads=plan.comparison_reads,
        )
        values = returned if result.outside_model else fill_missing_readings(result.choices, returned, read_saved)
        if any(value is not None for value in values.values()):
            source = check_source_readings(result, values, plan.checker, plan.search.settings.unsure_cost)
        result = SearchResult(result.source_class, result.choices, earlier_rooms | result.rooms_to_watch, result.outside_model)
    return SourceAssessmentResult(
        source=source,
        reading_order=tuple(choice.name for choice in result.choices),
        reads=sum(len(choice.points) for choice in result.choices),
        rooms_to_watch=tuple(sorted(result.rooms_to_watch)),
        recovered_reads=tuple(
            choice.name for choice in result.choices
            if returned[choice] is None and values[choice] is not None
        ),
        outside_model=result.outside_model,
        selected_readings=tuple(
            item for item in context.history
            if datetime.fromisoformat(item.received_at) <= datetime.fromisoformat(context.read_at)
            and (item.reading.point, item.reading.entity_id) in allowed_identity
            and any(item.simulation_second == _observation_second(plan, choice)
                    and item.reading.point in choice.points for choice in result.choices)
        ),
        calibration_checksum=plan.calibration_checksum,
        saved_readings_checked=len(context.history),
        reference_matches_history=plan.reference_matches_history,
        assessment_readings=tuple(
            item for item in context.history
            if any(item.simulation_second == _observation_second(plan, choice)
                   and item.reading.point in choice.points for choice in plan.assessment_choices)
        ),
        assessment_reference_readings=tuple(
            item for item in plan.reference_history
            if any(item.simulation_second == _observation_second(plan, choice)
                   and item.reading.point in choice.points for choice in plan.assessment_choices)
        ),
        reference_run_id=plan.reference_run_id, reference_checksum=plan.reference_checksum,
        reference_readings=tuple(
            item for item in plan.reference_history
            if any(item.simulation_second == _observation_second(plan, choice)
                   and item.reading.point in choice.points for choice in result.choices)
        ),
    )


def _observation_second(plan: SourceReadingPlan, choice: ReadingChoice) -> int:
    return choice.observed_second if choice.observed_second is not None else plan.first_second + choice.second


def _read_saved_values(
    plan: SourceReadingPlan, context: ReportBuildingContext,
) -> Callable[[ReadingChoice], float | None]:
    allowed = {(path.point, path.entity_id) for path in context.paths}
    saved: dict[tuple[int, str], PointReading] = {}
    for item in context.history:
        identity = item.reading.point, item.reading.entity_id
        if (identity not in allowed
            or datetime.fromisoformat(item.received_at) > datetime.fromisoformat(context.read_at)):
            continue
        key = item.simulation_second, item.reading.point
        if key in saved:
            raise ValueError("The saved report has two readings for the same point and time.")
        saved[key] = item.reading

    def read(choice: ReadingChoice) -> float | None:
        second = _observation_second(plan, choice)
        if context.through_simulation_second is None or second > context.through_simulation_second:
            return None
        points = tuple(saved.get((second, name)) for name in choice.points)
        if any(point is None for point in points):
            return None
        value = plan.make_value(choice, tuple(point for point in points if point is not None))
        if value is not None and not isfinite(value):
            raise ValueError("The saved points must give a finite reading value.")
        return value

    return read

def with_saved_source_history(
    context: ReportBuildingContext, history: tuple[TimedReading, ...],
) -> ReportBuildingContext:
    allowed = {(path.point, path.entity_id) for path in context.paths}
    through = context.through_simulation_second
    known = {
        (item.simulation_second, item.reading.point): item.reading for item in context.history
        if (item.reading.point, item.reading.entity_id) in allowed
        and datetime.fromisoformat(item.received_at) <= datetime.fromisoformat(context.read_at)
        and through is not None and item.simulation_second <= through
    }
    seen = set()
    for item in history:
        key = item.simulation_second, item.reading.point
        if (key in seen or through is None or item.simulation_second > through
            or item.simulation_second % context.run.step_seconds
            or (item.reading.point, item.reading.entity_id) not in allowed
            or datetime.fromisoformat(item.received_at) > datetime.fromisoformat(context.read_at)
            or datetime.fromisoformat(item.simulated_observed_at) != context.run.observed_at(item.simulation_second)
            or key in known and known[key] != item.reading):
            raise ValueError("Source history must match the report's run, points, values and time cutoff.")
        seen.add(key)
    return context.model_copy(update={"history": history})
