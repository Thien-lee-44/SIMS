"""Build a common latent model for source decisions and candidate readings."""

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, Self, cast

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.typing import NDArray

from incident_platform.buildings.analysis.measurement_search import (
    PossibleRun,
    ReadingChoice,
    SearchSettings,
)
from incident_platform.experiments.appleworm.calibration import CalibrationRow, SourceCheck
from incident_platform.experiments.appleworm.settings import (
    FACTOR_FIT_SEED,
    MINIMUM_VARIANCE_FRACTION,
    SHARED_FACTOR_NODES,
    NoiseModel,
)

FloatArray = NDArray[np.float64]


class _FactorEstimator(Protocol):
    components_: FloatArray
    noise_variance_: FloatArray

    def fit(self, values: FloatArray) -> Self: ...


class _FactorFactory(Protocol):
    def __call__(
        self, *, n_components: int, svd_method: str, random_state: int
    ) -> _FactorEstimator: ...


# These protocols cover only the public numerical interfaces used below.
ndtr = cast(Callable[[FloatArray], FloatArray], import_module("scipy.special").ndtr)
_factor_analysis = cast(_FactorFactory, import_module("sklearn.decomposition").FactorAnalysis)


class _ReadingModel:
    def __init__(
        self,
        choices: tuple[ReadingChoice, ...],
        paths: tuple[PossibleRun, ...],
        check: SourceCheck,
        settings: SearchSettings,
    ) -> None:
        self.choices = choices
        self.paths = paths
        self.settings = settings
        self.keys = [
            frozenset((choice.second, point) for point in choice.points) for choice in choices
        ]
        self.counts = np.array([len(choice.points) for choice in choices])
        self.seconds = np.array([choice.second for choice in choices])
        self.can_follow = np.array(
            [
                [
                    later.second >= first.second and used.isdisjoint(next_keys)
                    for later, next_keys in zip(choices, self.keys, strict=True)
                ]
                for first, used in zip(choices, self.keys, strict=True)
            ]
        )
        self.means = (check.signature + check.centers) * check.scale
        self.spread = np.sqrt(np.diag(check.noise[NoiseModel.SEPARATE])) * check.scale
        self.source_rows = np.array([check.classes == source for source in check.sources])
        bins = []
        for index, choice in enumerate(choices):
            cuts = np.array([-np.inf, *choice.cuts, np.inf])
            missing = 1 - (1 - settings.missing_read_chance) ** self.counts[index]
            available = np.diff(
                ndtr((cuts - self.means[:, index, None]) / self.spread[index]),
                axis=1,
            )
            bins.append(
                np.column_stack(
                    (
                        available * (1 - missing),
                        np.full(len(paths), missing),
                    )
                )
            )
        self.bins = np.array(bins)
        self.all_rooms: frozenset[str] = frozenset().union(
            *(rooms for path in paths for rooms in path.rooms_by_step),
        )

    def loss(self, weights: FloatArray) -> FloatArray:
        total = weights.sum(axis=-1)
        return np.asarray(
            np.minimum(
                total - weights.max(axis=-1),
                total * self.settings.unsure_cost,
            )
        )


class SharedErrorSearch(_ReadingModel):
    def __init__(
        self,
        choices: tuple[ReadingChoice, ...],
        paths: tuple[PossibleRun, ...],
        check: SourceCheck,
        settings: SearchSettings,
        normal_readings: Sequence[CalibrationRow],
    ) -> None:
        super().__init__(choices, paths, check, settings)
        normal = np.asarray([row["readings"] for row in normal_readings]) / check.scale
        fit = _factor_analysis(
            n_components=1,
            svd_method="lapack",
            random_state=FACTOR_FIT_SEED,
        ).fit(normal)
        total = np.diag(check.noise[NoiseModel.TOGETHER])
        load = fit.components_[0] / np.sqrt(np.square(fit.components_[0]) + fit.noise_variance_)
        # Keep marginal uncertainty unchanged when adding the common factor.
        load *= np.sqrt(total)
        unexplained = np.maximum(total - load**2, total * MINIMUM_VARIANCE_FRACTION)
        self.spread = np.sqrt(unexplained) * check.scale
        nodes, weights = hermgauss(SHARED_FACTOR_NODES)
        self.start_weights = np.tile(weights / (weights.sum() * len(paths)), len(paths))
        self.means = (
            self.means[:, None, :]
            + np.sqrt(2) * nodes[None, :, None] * (load * check.scale)[None, None, :]
        ).reshape(-1, len(choices))
        self.source_rows = np.repeat(self.source_rows, len(nodes), axis=1)
        bins = []
        for column, choice in enumerate(choices):
            cuts = np.r_[-np.inf, choice.cuts, np.inf][None, :]
            missing = 1 - (1 - settings.missing_read_chance) ** self.counts[column]
            values = ndtr((cuts - self.means[:, column, None]) / self.spread[column])
            bins.append(
                np.column_stack(
                    (
                        np.diff(values, axis=1) * (1 - missing),
                        np.full(len(self.means), missing),
                    )
                )
            )
        self.bins = np.array(bins)
        check.noise[NoiseModel.SHARED] = np.diag(unexplained) + np.outer(load, load)
