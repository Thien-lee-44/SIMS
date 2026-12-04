"""Check the source using the values of readings chosen by the search."""

from collections.abc import Mapping
from importlib import import_module
from math import fsum, isclose, isfinite, log

from incident_platform.buildings.analysis.measurement_search import PossibleRun, ReadingChoice


def source_log_weights(
    runs: tuple[PossibleRun, ...], source_priors: Mapping[str, float] | None,
) -> tuple[float, ...]:
    """Keep declared source priors independent of the number of saved paths."""
    if source_priors is None:
        return tuple(-log(len(runs)) for _ in runs)
    counts = {source: sum(run.source_class == source for run in runs) for source in {run.source_class for run in runs}}
    if (source_priors.keys() != counts.keys()
        or any(not isfinite(value) or value <= 0 for value in source_priors.values())
        or not isclose(fsum(source_priors.values()), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Give each source a positive prior, with the total equal to one.")
    return tuple(log(source_priors[run.source_class]) - log(counts[run.source_class]) for run in runs)


class ReadingLikelihood:
    def __init__(
        self,
        choices: tuple[ReadingChoice, ...],
        runs: tuple[PossibleRun, ...],
        reading_errors: Mapping[str, float],
        *, source_priors: Mapping[str, float] | None = None,
    ) -> None:
        if reading_errors.keys() != {choice.name for choice in choices} or any(
            not isfinite(error) or error <= 0 for error in reading_errors.values()
        ):
            raise ValueError("Give each reading choice a positive error scale.")
        try:
            self._arrays = import_module("numpy")
            self._normal = import_module("scipy.stats").norm
            self._sum_logs = import_module("scipy.special").logsumexp
        except ModuleNotFoundError as error:
            raise ValueError("Install the building-study extra to check raw readings.") from error
        self._positions = {choice.name: index for index, choice in enumerate(choices)}
        self._errors = self._arrays.array([reading_errors[choice.name] for choice in choices])
        self._values = self._arrays.array([run.readings for run in runs])
        self._log_weights = self._arrays.array(source_log_weights(runs, source_priors))
        labels = self._arrays.array([run.source_class for run in runs])
        self._source_rows = {label: labels == label for label in sorted(set(labels))}

    def find_source(
        self,
        choices: tuple[ReadingChoice, ...],
        readings: Mapping[ReadingChoice, float | None],
        unsure_cost: float,
    ) -> str | None:
        used = [choice for choice in choices if readings[choice] is not None]
        positions = [self._positions[choice.name] for choice in used]
        values = self._arrays.array([readings[choice] for choice in used])
        scores = self._normal.logpdf(
            values, loc=self._values[:, positions], scale=self._errors[positions]
        ).sum(axis=1) + self._log_weights
        source_scores = {
            str(label): float(self._sum_logs(scores[rows]))
            for label, rows in self._source_rows.items()
        }
        total = float(self._sum_logs(list(source_scores.values())))
        if not isfinite(total):
            return None
        best = max(source_scores, key=source_scores.__getitem__)
        cutoff = log(1 - unsure_cost)
        confidence = source_scores[best] - total
        if confidence > cutoff and not isclose(confidence, cutoff, rel_tol=0, abs_tol=1e-12):
            return best
        return None
