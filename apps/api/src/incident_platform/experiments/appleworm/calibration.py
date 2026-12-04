"""Fit the shared reading scales from normal calibration observations."""

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Protocol, Self, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from incident_platform.experiments.appleworm.settings import NoiseModel

FloatArray = NDArray[np.float64]


class _CovarianceEstimator(Protocol):
    covariance_: FloatArray

    def fit(self, values: FloatArray) -> Self: ...


# The numerical dependency does not ship typing for the interface consumed here.
_covariance_estimator = cast(
    Callable[[], _CovarianceEstimator], import_module("sklearn.covariance").LedoitWolf
)


class CalibrationRow(TypedDict):
    readings: list[float]


class SignatureRow(CalibrationRow):
    source: str


class SourceCheck:
    def __init__(
        self,
        predicted: Sequence[SignatureRow],
        reference: Sequence[CalibrationRow],
        scales: FloatArray,
    ) -> None:
        self.signature: FloatArray = np.asarray([row["readings"] for row in predicted]) / scales
        self.sources: list[str] = sorted({row["source"] for row in predicted})
        self.classes: NDArray[np.str_] = np.asarray([row["source"] for row in predicted])
        self.scale = scales
        normalized = np.asarray([row["readings"] for row in reference]) / scales
        self.centers: FloatArray = normalized.mean(axis=0)
        full = _covariance_estimator().fit(normalized).covariance_
        self.noise: dict[str, FloatArray] = {
            NoiseModel.INDEPENDENT: np.eye(len(scales)),
            NoiseModel.SEPARATE: np.diag(np.diag(full)),
            NoiseModel.TOGETHER: full,
        }
