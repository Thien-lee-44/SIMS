"""Choose saved measurements relative to a checked operating reference."""

from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime
from itertools import combinations, pairwise
from math import fsum, sqrt
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, FiniteFloat

from incident_platform.buildings.analysis.measurement_likelihood import ReadingLikelihood
from incident_platform.buildings.analysis.measurement_search import (
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchSettings,
)
from incident_platform.buildings.analysis.probability_search import (
    MAX_PATH_STANDARD_ERRORS,
    ProbabilityReadingSearch,
)
from incident_platform.buildings.analysis.reading_patterns import compare_reading_patterns
from incident_platform.buildings.analysis.reading_reference import (
    ReadingReference,
    ReadingReferenceFiles,
)
from incident_platform.buildings.analysis.source_readings import (
    MAX_SOURCE_READ_POINTS,
    MAX_SOURCE_WAIT_SECONDS,
    SourceReadingPlan,
    with_saved_source_history,
)
from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.reports.incident_context import ReportBuildingContext, TimedReading
from incident_platform.buildings.simulation.observations import PointReading, ReadingKind
from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.ingestion.service import AcceptedEvidence

if TYPE_CHECKING:
    from incident_platform.buildings.analysis.analysis_sources import CheckedSources

type LoadReadingHistory = Callable[
    [ReportBuildingContext, tuple[int, ...]], Awaitable[tuple[TimedReading, ...]]
]


class SourceReadingUnavailable(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class CalibrationPoint(DesignRecord):
    point: StableId
    entity_id: StableId
    quantity: ReadingKind
    unit: str
    error_scale: Annotated[FiniteFloat, Field(gt=0)]


class CalibrationRow(DesignRecord):
    source_class: StableId
    run_id: StableId
    recording_checksum: BuildingHash
    values: tuple[FiniteFloat, ...]
    rooms_by_step: tuple[tuple[StableId, ...], ...]
    reference_run_id: StableId | None = None
    reference_recording_checksum: BuildingHash | None = None
    reference_values: tuple[FiniteFloat, ...] | None = None


class ReadingCalibration(DesignRecord):
    schema_id: Literal["building_temporal_reading_calibration"]
    building_id: StableId
    model_checksum: BuildingHash
    signal_map_checksum: BuildingHash
    uncertainty_policy: str
    policy_source_checksum: BuildingHash
    settings: SearchSettings
    extra_read_limit: Annotated[int, Field(ge=0, le=2)]
    times: tuple[int, ...]
    points: Annotated[tuple[CalibrationPoint, ...], Field(min_length=1)]
    rows: Annotated[tuple[CalibrationRow, ...], Field(min_length=2)]
    baseline_source: StableId | None = None


def point_value(choice: ReadingChoice, points: tuple[PointReading, ...]) -> float | None:
    if tuple(point.point for point in points) != choice.points:
        return None
    if len(points) == 1:
        return float(points[0].value)
    if len(points) == 2:
        return float(points[0].value) - float(points[1].value)
    return None


def _feature_error(values: tuple[float, ...], model: ReadingCalibration, fallback: float) -> float:
    residuals: list[float] = []
    degrees = 0
    for source in {row.source_class for row in model.rows}:
        group = [value for value, row in zip(values, model.rows, strict=True) if row.source_class == source]
        if len(group) < 2:
            continue
        mean = fsum(group) / len(group)
        residuals.extend((value - mean) ** 2 for value in group)
        degrees += len(group) - 1
    variance = fsum(residuals) / degrees if degrees else 0.0
    # Retain the independently measured model dispersion when the projected
    # feature has no spread. Do not invent a sensor-noise floor.
    return sqrt(variance) if variance > 0 else fallback


class ReferenceReadingLikelihood:
    def __init__(
        self, likelihood: ReadingLikelihood, baseline: str, all_matched: bool,
        choices: tuple[ReadingChoice, ...], values: Mapping[ReadingChoice, float],
        runs: tuple[PossibleRun, ...], errors: Mapping[str, float],
    ) -> None:
        self._likelihood, self._baseline, self._all_matched = likelihood, baseline, all_matched
        self._choices, self._values, self._runs, self._errors = choices, values, runs, errors

    def find_source(
        self, choices: tuple[ReadingChoice, ...], readings: Mapping[ReadingChoice, float | None],
        unsure_cost: float,
    ) -> str | None:
        # All these samples were already loaded from the cutoff-bound history.
        # Selected evidence does not limit the consistency check on known data.
        source = self._likelihood.find_source(self._choices, self._values, unsure_cost)
        if source is None or (source == self._baseline) != self._all_matched:
            return None
        compatible = any(
            run.source_class == source and all(
                abs(self._values[choice] - expected) <= MAX_PATH_STANDARD_ERRORS * self._errors[choice.name]
                for choice, expected in zip(self._choices, run.readings, strict=True)
            )
            for run in self._runs
        )
        return source if compatible else None


class CalibratedReadingPlans:
    def __init__(self, sources: "CheckedSources", load_history: LoadReadingHistory | None = None) -> None:
        self.models: dict[tuple[str, str, str], tuple[ReadingCalibration, str]] = {}
        self.references: dict[tuple[str, str], ReadingReference] = {}
        self._load_history = load_history
        for building_id, building in sources.buildings.items():
            for raw, root in building.reading_references:
                definition = ReadingReferenceFiles.model_validate(strict_json_loads(raw))
                key = building_id, definition.current_run_id
                if key in self.references or definition.reference_run.source.building_id != building_id:
                    raise ValueError("An operating reference must identify one building and current run.")
                self.references[key] = ReadingReference(definition, root)
            for raw in building.reading_models:
                profile = ReadingCalibration.model_validate(strict_json_loads(raw))
                model_key = profile.building_id, profile.model_checksum, profile.signal_map_checksum
                point_names = tuple(point.point for point in profile.points)
                if profile.building_id != building_id or model_key in self.models:
                    raise ValueError("A reading model must identify one distinct building and simulator.")
                if (not profile.times or tuple(sorted(set(profile.times))) != profile.times
                    or profile.times[0] < 0 or len(set(point_names)) != len(point_names)
                    or profile.settings.read_limit + profile.extra_read_limit > MAX_SOURCE_READ_POINTS
                    or profile.settings.last_second > MAX_SOURCE_WAIT_SECONDS):
                    raise ValueError("Check distinct points, ordered times and the acquisition budget.")
                if any(point.quantity not in (ReadingKind.TEMPERATURE, ReadingKind.AIRFLOW) for point in profile.points):
                    raise ValueError("Reading models may contain only physical temperature and airflow.")
                classes = {row.source_class for row in profile.rows}
                if len(classes) < 2 or profile.baseline_source is not None and profile.baseline_source not in classes:
                    raise ValueError("A source model requires multiple candidate sources and a registered baseline.")
                size = len(profile.times) * len(profile.points)
                if any(len(row.values) != size or len(row.rooms_by_step) != len(profile.times)
                       or row.reference_values is not None and len(row.reference_values) != size
                       for row in profile.rows):
                    raise ValueError("Every model path and its reference must cover the same points and times.")
                self.models[model_key] = profile, hash_bytes(raw)

    def register_reference(self, reference: ReadingReference) -> None:
        definition = reference.definition
        key = (definition.reference_run.source.building_id, definition.current_run_id)
        if key in self.references:
            raise ValueError("A reading reference is already registered for this run.")
        self.references[key] = reference

    async def plan(self, report: AcceptedEvidence, context: ReportBuildingContext) -> SourceReadingPlan:
        selected = self.models.get((
            context.run.source.building_id, context.run.model_checksum, context.run.signal_map_checksum,
        ))
        if selected is None:
            raise SourceReadingUnavailable(
                "model_map_not_supported" if self.models else "independent_measurements_not_prepared"
            )
        model, checksum = selected
        calibration_ids = {
            value.removeprefix("building_") for row in model.rows
            for value in (row.run_id, row.reference_run_id) if value is not None
        }
        if context.run.run_id.removeprefix("building_") in calibration_ids:
            raise SourceReadingUnavailable("calibration_run_cannot_be_evaluated")
        through = context.through_simulation_second
        if through is None:
            raise SourceReadingUnavailable("saved_reading_time_unavailable")
        if model.baseline_source is None or any(
            row.reference_values is None or row.reference_run_id is None
            or row.reference_recording_checksum is None for row in model.rows
        ):
            raise SourceReadingUnavailable("calibration_operating_references_not_prepared")
        definition = self.references.get((context.run.source.building_id, context.run.run_id))
        if definition is None:
            raise SourceReadingUnavailable("matched_operating_reference_unavailable")
        if self._load_history is not None:
            # Saved telemetry uses the current run's communication step, not the calibration grid.
            history = await self._load_history(
                context, tuple(range(0, through + 1, context.run.step_seconds)),
            )
            context = with_saved_source_history(context, history)
        allowed = {(path.point, path.entity_id) for path in context.paths}
        saved_history = tuple(
            item for item in context.history if item.simulation_second <= through
            and datetime.fromisoformat(item.received_at) <= datetime.fromisoformat(context.read_at)
            and (item.reading.point, item.reading.entity_id) in allowed
        )
        context = context.model_copy(update={"history": saved_history})
        saved = {(item.simulation_second, item.reading.point): item.reading for item in saved_history}
        if len(saved) != len(saved_history):
            raise SourceReadingUnavailable("duplicate_saved_physical_readings")
        reference_history = definition.read(context)
        references = {(item.simulation_second, item.reading.point): item.reading for item in reference_history}
        if not saved or not saved.keys() <= references.keys():
            raise SourceReadingUnavailable("matched_reference_readings_incomplete")
        for key, observed in saved.items():
            other = references[key]
            if (observed.entity_id, observed.kind, observed.unit) != (other.entity_id, other.kind, other.unit):
                raise SourceReadingUnavailable("physical_reading_contract_mismatch")
        all_matched = all(value.value == references[key].value for key, value in saved.items())
        positions = {point.point: i for i, point in enumerate(model.points)}
        if any(value.point not in positions and value.value != references[key].value for key, value in saved.items()):
            raise SourceReadingUnavailable("observed_physical_point_not_calibrated")
        indices = tuple(i for i, point in enumerate(model.points) if (point.point, point.entity_id) in allowed)
        for observed in saved.values():
            if observed.point not in positions:
                continue
            point = model.points[positions[observed.point]]
            if (observed.entity_id, observed.kind, observed.unit) != (point.entity_id, point.quantity, point.unit):
                raise SourceReadingUnavailable("physical_reading_contract_mismatch")
        residual_rows = tuple(
            tuple(value - reference for value, reference in zip(row.values, row.reference_values, strict=True))
            for row in model.rows if row.reference_values is not None
        )
        path_rooms = {(path.point, path.entity_id): path.room_id for path in context.paths}
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i in indices:
            point = model.points[i]
            group = (point.unit, path_rooms[point.point, point.entity_id]) if point.quantity == ReadingKind.TEMPERATURE else (point.point, point.entity_id)
            groups[group].append(i)
        choices: list[ReadingChoice] = []
        values_by_run: list[list[float]] = [[] for _ in model.rows]
        errors: dict[str, float] = {}
        returned: dict[ReadingChoice, float] = {}

        def add(name: str, second: int, point_indices: tuple[int, ...], values: tuple[float, ...], value: float) -> ReadingChoice:
            distinct = sorted(set(values))
            cuts = tuple(left + (right - left) / 2 for left, right in pairwise(distinct))
            choice = ReadingChoice(name, 0, tuple(model.points[i].point for i in point_indices), cuts, second)
            fallback = sum(model.points[i].error_scale for i in point_indices)
            error = _feature_error(values, model, fallback)
            choices.append(choice)
            errors[name], returned[choice] = error, value
            for row_values, number in zip(values_by_run, values, strict=True):
                row_values.append(number)
            return choice

        for group_indices in groups.values():
            times = sorted({time for time, _ in saved if all((time, model.points[i].point) in saved for i in group_indices)})
            if not times:
                continue
            def observed_size(time: int, group: tuple[int, ...] = tuple(group_indices)) -> float:
                return sum(((saved[time, model.points[i].point].value - references[time, model.points[i].point].value)
                            / model.points[i].error_scale) ** 2 for i in group)
            second = max(times, key=lambda time: (observed_size(time), -time))
            model_steps = tuple(max(range(len(model.times)), key=lambda step: (
                sum((row[step * len(model.points) + i] / model.points[i].error_scale) ** 2 for i in group_indices),
                -step,
            )) for row in residual_rows)
            for i in group_indices:
                point = model.points[i]
                values = tuple(row[step * len(model.points) + i] for row, step in zip(residual_rows, model_steps, strict=True))
                value = float(saved[second, point.point].value - references[second, point.point].value)
                add(f"{point.point}_at_{second}", second, (i,), values, value)
            for left, right in combinations(group_indices, 2):
                values = tuple(row[step * len(model.points) + left] - row[step * len(model.points) + right]
                               for row, step in zip(residual_rows, model_steps, strict=True))
                a, b = model.points[left], model.points[right]
                value = (saved[second, a.point].value - references[second, a.point].value
                         - saved[second, b.point].value + references[second, b.point].value)
                add(f"{a.entity_id}_minus_{b.entity_id}_at_{second}", second, (left, right), values, float(value))
        if not choices:
            raise SourceReadingUnavailable("compatible_physical_readings_unavailable")
        runs = tuple(PossibleRun(
            row.source_class, tuple(values), tuple(frozenset(rooms) for rooms in row.rooms_by_step),
        ) for row, values in zip(model.rows, values_by_run, strict=True))
        patterns = compare_reading_patterns(
            tuple(choices), runs, errors, returned,
            {point.point: point.quantity for point in model.points},
        )
        choice_tuple = patterns.choices
        first = max(choice_tuple, key=lambda choice: abs(patterns.values[choice]) / patterns.errors[choice.name])
        settings = replace(model.settings, last_second=0, first_read_name=first.name)
        classes = {run.source_class for run in patterns.runs}
        priors = {source: 1 / len(classes) for source in classes}
        search = ProbabilityReadingSearch(choice_tuple, patterns.runs, settings, patterns.errors, source_priors=priors)
        likelihood = ReferenceReadingLikelihood(
            ReadingLikelihood(choice_tuple, patterns.runs, patterns.errors, source_priors=priors),
            model.baseline_source, all_matched, choice_tuple, patterns.values, patterns.runs, patterns.errors,
        )

        def reference_difference(choice: ReadingChoice, points: tuple[PointReading, ...]) -> float | None:
            if tuple(point.point for point in points) != choice.points or choice.observed_second is None:
                return None
            residuals = tuple(float(point.value - references[choice.observed_second, point.point].value)
                              for point in points)
            return patterns.value(choice, residuals)

        return SourceReadingPlan(
            search=search, method=SearchMethod.ENTROPY_PER_SECOND,
            first_second=min(choice.observed_second for choice in choices if choice.observed_second is not None),
            building_run_id=context.run.run_id, report_id=report.record.evidence_id,
            model_checksum=context.run.model_checksum, signal_map_checksum=context.run.signal_map_checksum,
            returned_values=patterns.values, checker=likelihood, make_value=reference_difference,
            calibration_checksum=checksum, extra_read_limit=model.extra_read_limit,
            saved_history=saved_history,
            reference_history=reference_history, reference_run_id=definition.definition.reference_run.run_id,
            reference_checksum=definition.definition.files.reference_observations.checksum,
            assessment_choices=choice_tuple, reference_matches_history=all_matched,
        )
