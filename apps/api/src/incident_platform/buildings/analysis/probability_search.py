"""Choose readings using the uncertainty of independent model paths."""

from collections.abc import Callable, Mapping
from importlib import import_module
from math import isclose, isfinite
from typing import TYPE_CHECKING

from incident_platform.buildings.analysis.measurement_likelihood import source_log_weights
from incident_platform.buildings.analysis.measurement_search import (
    MeasurementSearch,
    PossibleRun,
    ReadingChoice,
    SearchMethod,
    SearchResult,
    SearchSettings,
    TemperaturePairCheck,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


# This is the fixed compatibility rule in the supplied source-value study.
MAX_PATH_STANDARD_ERRORS = 4.0


class ProbabilityReadingSearch(MeasurementSearch):
    def __init__(
        self, choices: tuple[ReadingChoice, ...], runs: tuple[PossibleRun, ...],
        settings: SearchSettings, reading_errors: Mapping[str, float],
        *, source_priors: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(choices, runs, settings)
        if reading_errors.keys() != {choice.name for choice in choices} or any(
            not isfinite(error) or error <= 0 for error in reading_errors.values()
        ):
            raise ValueError("Give every reading its independent positive model error scale.")
        self._np = import_module("numpy")
        self._special = import_module("scipy.special")
        self._normal = import_module("scipy.stats").norm
        self._values = self._np.asarray([run.readings for run in runs], dtype=float)
        self._initial_log_weights = self._np.asarray(source_log_weights(runs, source_priors))
        self._errors = self._np.asarray([reading_errors[c.name] for c in choices])
        self._sources = sorted({run.source_class for run in runs})
        self._source_paths = self._np.asarray([
            [run.source_class == source for source in self._sources] for run in runs
        ], dtype=float)
        self._rooms = tuple(frozenset().union(*run.rooms_by_step) for run in runs)
        self._groups = []
        for index, choice in enumerate(choices):
            limits = self._np.asarray([-self._np.inf, *choice.cuts, self._np.inf])
            self._groups.append(self._np.diff(self._special.ndtr(
                (limits - self._values[:, index, None]) / self._errors[index]
            ), axis=1))

    def _choose(self, weights: "NDArray[np.float64]", used: int, second: int, remaining: int) -> int | None:
        # Numpy arrays remain internal; public records use the shared typed models.
        shares = weights @ self._source_paths
        before = -self._special.xlogy(shares, shares).sum()
        ready = max(shares) > 1 - self.settings.unsure_cost
        ranked = []
        for index in self._next_choices(used, second, remaining):
            mass = self._source_paths.T @ (weights[:, None] * self._groups[index])
            outcomes = mass.sum(axis=0)
            after = -self._special.xlogy(mass, self._np.divide(
                mass, outcomes, out=self._np.zeros_like(mass), where=outcomes > 0,
            )).sum()
            choice = self.choices[index]
            size, wait = len(choice.points), choice.second - second
            chance = (1 - self.settings.missing_read_chance) ** size
            gain = chance * max(0.0, float(before - after))
            seconds = wait + size * self.settings.estimated_point_read_seconds
            stop_error = min(1 - max(shares), self.settings.unsure_cost)
            after_error = self._np.minimum(
                outcomes - mass.max(axis=0), self.settings.unsure_cost * outcomes,
            ).sum()
            benefit = chance * (stop_error - after_error)
            cost = size * self.settings.read_cost + wait * self.settings.wait_cost_per_second
            if gain > 1e-12 and (not ready or benefit > cost):
                ranked.append((float(gain / seconds), float(benefit - cost), -index))
        return -max(ranked)[2] if ranked else None

    def run(
        self, method: SearchMethod, read: Callable[[ReadingChoice], float | None], *,
        temperature_pair: TemperaturePairCheck | None = None,
        comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = (),
    ) -> SearchResult:
        if method != SearchMethod.ENTROPY_PER_SECOND or temperature_pair is not None:
            raise ValueError("Use the probability reading policy with registered comparison pairs.")
        self.check_comparison_reads(comparison_reads)
        return self._read_values(read, (), self.settings.read_limit, comparison_reads)

    def continue_run(
        self, method: SearchMethod, read: Callable[[ReadingChoice], float | None],
        previous_readings: tuple[tuple[ReadingChoice, float | None], ...], *,
        extra_reads: int, comparison_reads: tuple[tuple[ReadingChoice, ReadingChoice], ...] = (),
    ) -> SearchResult:
        if (method != SearchMethod.ENTROPY_PER_SECOND or extra_reads < 1
            or sum(len(c.points) for c, _ in previous_readings) != self.settings.read_limit):
            raise ValueError("Extend only a fully used reading budget.")
        self.check_comparison_reads(comparison_reads)
        return self._read_values(
            read, previous_readings, self.settings.read_limit + extra_reads, comparison_reads,
        )

    def _read_values(
        self, read: Callable[[ReadingChoice], float | None],
        previous: tuple[tuple[ReadingChoice, float | None], ...], limit: int,
        pairs: tuple[tuple[ReadingChoice, ReadingChoice], ...],
    ) -> SearchResult:
        log_weights = self._initial_log_weights.copy()
        compatible = self._np.ones(len(self._values), dtype=bool)
        used, second, remaining, observed = 0, 0, limit, 0
        taken: list[ReadingChoice] = []
        previous_index = 0
        while remaining:
            if previous_index < len(previous):
                choice, value = previous[previous_index]
                previous_index += 1
                index = self.choices.index(choice)
                if used & (1 << index) or choice.second < second or len(choice.points) > remaining:
                    raise ValueError("Previous reads must keep their point budget and availability.")
            else:
                comparison = self._next_comparison(pairs, taken, second, remaining)
                if not taken and self.settings.first_read_name is not None:
                    comparison = next(choice for choice in self.choices if choice.name == self.settings.first_read_name)
                next_index = (self.choices.index(comparison) if comparison is not None else
                         self._choose(self._np.exp(log_weights), used, second, remaining))
                if next_index is None:
                    break
                index = next_index
                choice = self.choices[index]
                value = read(choice)
            taken.append(choice)
            used |= self._used_choices[index]
            second = choice.second
            remaining -= len(choice.points)
            if value is None:
                continue
            if not isfinite(value):
                raise ValueError("Use a finite reading or mark it missing.")
            observed += 1
            delta = (value - self._values[:, index]) / self._errors[index]
            log_weights += self._normal.logpdf(delta)
            total = float(self._special.logsumexp(log_weights))
            if not isfinite(total):
                return SearchResult(None, tuple(taken), frozenset().union(*self._rooms), True)
            log_weights -= total
            compatible &= self._np.abs(delta) <= MAX_PATH_STANDARD_ERRORS
            if not compatible.any():
                return SearchResult(None, tuple(taken), frozenset().union(*self._rooms), True)
        shares = self._np.exp(log_weights) @ self._source_paths
        best = int(shares.argmax())
        cutoff = 1 - self.settings.unsure_cost
        source = self._sources[best] if (
            observed and compatible.any() and shares[best] > cutoff
            and not isclose(float(shares[best]), cutoff, rel_tol=0, abs_tol=1e-12)
        ) else None
        rooms = (frozenset().union(*(room for room, keep in zip(self._rooms, compatible, strict=True) if keep))
                 if compatible.any() else frozenset().union(*self._rooms))
        return SearchResult(source, tuple(taken), rooms, bool(observed and not compatible.any()))
