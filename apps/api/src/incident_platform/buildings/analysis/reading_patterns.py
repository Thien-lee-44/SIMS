"""Compare physical reading patterns without treating fault size as its source."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise
from math import fsum, sqrt, ulp

from incident_platform.buildings.analysis.measurement_search import PossibleRun, ReadingChoice
from incident_platform.buildings.simulation.observations import ReadingKind


class PatternValue(StrEnum):
    SINGLE = "single"
    DIFFERENCE = "difference"
    COMMON = "common"


@dataclass(frozen=True, slots=True)
class ReadingPattern:
    choice: ReadingChoice
    indices: tuple[int, ...]
    quantity: ReadingKind
    operation: PatternValue

    def value(self, residuals: tuple[float, ...]) -> float:
        if self.operation == PatternValue.SINGLE:
            return residuals[0]
        if self.operation == PatternValue.DIFFERENCE:
            return abs(residuals[0] - residuals[1])
        return min(residuals, key=abs)


@dataclass(frozen=True, slots=True)
class ReadingPatterns:
    patterns: tuple[ReadingPattern, ...]
    runs: tuple[PossibleRun, ...]
    errors: Mapping[str, float]
    values: Mapping[ReadingChoice, float]
    scales: Mapping[ReadingKind, float]

    @property
    def choices(self) -> tuple[ReadingChoice, ...]:
        return tuple(pattern.choice for pattern in self.patterns)

    def value(self, choice: ReadingChoice, residuals: tuple[float, ...]) -> float:
        pattern = next(item for item in self.patterns if item.choice == choice)
        scale = self.scales[pattern.quantity]
        return pattern.value(residuals) / scale if scale else 0.0


def compare_reading_patterns(
    choices: tuple[ReadingChoice, ...], runs: tuple[PossibleRun, ...],
    errors: Mapping[str, float], values: Mapping[ReadingChoice, float],
    quantities: Mapping[str, ReadingKind],
) -> ReadingPatterns:
    singles = {
        (choice.points[0], choice.observed_second): index
        for index, choice in enumerate(choices) if len(choice.points) == 1
    }
    pairs = tuple(choice for choice in choices if len(choice.points) == 2
                  and all(quantities[point] == ReadingKind.TEMPERATURE for point in choice.points))
    paired = {point for choice in pairs for point in choice.points}
    patterns = [ReadingPattern(choice, (index,), quantities[choice.points[0]], PatternValue.SINGLE)
                for index, choice in enumerate(choices)
                if len(choice.points) == 1 and choice.points[0] not in paired]
    for choice in pairs:
        indices = tuple(singles[point, choice.observed_second] for point in choice.points)
        patterns.extend((
            ReadingPattern(choice, indices, ReadingKind.TEMPERATURE, PatternValue.DIFFERENCE),
            ReadingPattern(replace(choice, name=choice.name + "_common"), indices,
                           ReadingKind.TEMPERATURE, PatternValue.COMMON),
        ))
    observed = tuple(pattern.value(tuple(values[choices[i]] for i in pattern.indices))
                     for pattern in patterns)
    matrix = tuple(tuple(pattern.value(tuple(run.readings[i] for i in pattern.indices))
                         for pattern in patterns) for run in runs)
    kinds = {pattern.quantity for pattern in patterns}

    relative = {
        kind for kind in kinds
        if sum(pattern.quantity == kind for pattern in patterns) > 1
        and any(value != 0 for row in matrix for pattern, value in zip(patterns, row, strict=True)
                if pattern.quantity == kind)
    }

    def scales(row: tuple[float, ...]) -> dict[ReadingKind, float]:
        # One channel cannot describe a relative pattern. Keep its magnitude,
        # as well as unrepresented quantities, for the ordinary compatibility check.
        return {kind: max(abs(value) for pattern, value in zip(patterns, row, strict=True)
                          if pattern.quantity == kind) if kind in relative else 1.0 for kind in kinds}

    observed_scales = scales(observed)
    row_scales = tuple(scales(row) for row in matrix)
    # The raw evidence keeps magnitude and units. Search compares the relative
    # pattern within each physical quantity, not temperatures against airflow.
    compared = tuple(tuple(value / scale[pattern.quantity] if scale[pattern.quantity] else 0.0
                           for pattern, value in zip(patterns, row, strict=True))
                     for row, scale in zip(matrix, row_scales, strict=True))
    returned = tuple(value / observed_scales[pattern.quantity] if observed_scales[pattern.quantity] else 0.0
                     for pattern, value in zip(patterns, observed, strict=True))
    checked_patterns: list[ReadingPattern] = []
    checked_errors: dict[str, float] = {}
    for index, pattern in enumerate(patterns):
        series = tuple(row[index] for row in compared)
        squared: list[float] = []
        degrees = 0
        for source in {run.source_class for run in runs}:
            group = [value for value, run in zip(series, runs, strict=True) if run.source_class == source]
            if len(group) > 1:
                mean = fsum(group) / len(group)
                squared.extend((value - mean) ** 2 for value in group)
                degrees += len(group) - 1
        variance = fsum(squared) / degrees if degrees else 0.0
        scale = max(row[pattern.quantity] for row in row_scales)
        if not scale:
            raise ValueError("The calibration has no changed pattern for this physical quantity.")
        fallback = sum(errors[choices[i].name] for i in pattern.indices) / scale
        representation = ulp(max(abs(value) for value in series))
        error = sqrt(variance) if variance > representation ** 2 else fallback
        cuts = tuple(sorted({left + (right - left) / 2 for left, right in pairwise(sorted(set(series)))}))
        choice = replace(pattern.choice, name=pattern.choice.name + "_pattern", cuts=cuts)
        checked_patterns.append(replace(pattern, choice=choice))
        checked_errors[choice.name] = error
    checked_runs = tuple(replace(run, readings=row) for run, row in zip(runs, compared, strict=True))
    return ReadingPatterns(tuple(checked_patterns), checked_runs, checked_errors,
                           dict(zip((item.choice for item in checked_patterns), returned, strict=True)),
                           observed_scales)
