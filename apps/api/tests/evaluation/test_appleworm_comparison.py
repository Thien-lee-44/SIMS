"""Check the probability calculations on a small fully enumerated reading model."""

from math import exp, fsum, log
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from incident_platform.buildings.analysis.measurement_search import (
    PossibleRun,
    ReadingChoice,
    SearchSettings,
)
from incident_platform.experiments.appleworm.calibration import (
    CalibrationRow,
    SignatureRow,
    SourceCheck,
)
from incident_platform.experiments.appleworm.files import read_object
from incident_platform.experiments.appleworm.search_model import SharedErrorSearch
from incident_platform.experiments.appleworm.settings import NoiseModel, Policy
from incident_platform.experiments.appleworm.shared_bayes import SharedBayesKernel
from incident_platform.experiments.appleworm.summary import validate_analysis_plan

FloatArray = NDArray[np.float64]


@pytest.fixture
def shared_model() -> tuple[SharedBayesKernel, SourceCheck]:
    return build_shared_model()


def build_shared_model() -> tuple[SharedBayesKernel, SourceCheck]:
    """Two classes share single-channel marginals but differ in their reading pairs."""
    choices = (
        ReadingChoice("earlier_temperature", -300, ("room_temperature",), (-0.2, 0.2)),
        ReadingChoice("current_temperature", 0, ("room_temperature",), (-0.2, 0.2)),
        ReadingChoice("current_airflow", 0, ("supply_airflow",), (-0.2, 0.2)),
        ReadingChoice("current_pair", 0, ("room_temperature", "supply_airflow"), (-0.2, 0.2)),
        ReadingChoice("later_temperature", 300, ("room_temperature",), (-0.2, 0.2)),
        ReadingChoice("disabled_temperature", 300, ("other_temperature",), (-0.2, 0.2)),
        ReadingChoice("after_deadline_temperature", 900, ("room_temperature",), (-0.2, 0.2)),
    )
    signatures: list[SignatureRow] = [
        {"source": "normal", "readings": [0.0, -1.0, -1.0, 0.0, -0.8, 0.0, 0.0]},
        {"source": "normal", "readings": [0.0, 1.0, 1.0, 0.0, 0.8, 0.0, 0.0]},
        {"source": "air_loss", "readings": [0.0, -1.0, 1.0, 0.0, -0.8, 0.0, 0.0]},
        {"source": "air_loss", "readings": [0.0, 1.0, -1.0, 0.0, 0.8, 0.0, 0.0]},
    ]
    draws = np.random.default_rng(73821).normal(0.0, 0.04, (20, len(choices)))
    draws += np.linspace(-0.3, 0.3, len(draws))[:, None]
    normal: list[CalibrationRow] = [{"readings": values.tolist()} for values in draws]
    check = SourceCheck(signatures, normal, np.ones(len(choices)))
    paths = tuple(
        PossibleRun(
            row["source"],
            tuple(row["readings"]),
            (frozenset({"north_room"}) if row["source"] == "air_loss" else frozenset(),) * 3,
        )
        for row in signatures
    )
    settings = SearchSettings(4, 600, 0.25, 0.015, 0.00006, 0.11)
    search = SharedErrorSearch(choices, paths, check, settings, normal)
    return SharedBayesKernel(
        search,
        check.sources,
        pair_batch_size=2,
        candidate_mask=(False, True, True, True, True, False, True),
    ), check


def class_mass(kernel: SharedBayesKernel, weights: FloatArray) -> list[float]:
    labels = [path.source_class for path in kernel.paths for _ in range(kernel.factor_count)]
    return [
        fsum(
            float(weight) for weight, label in zip(weights, labels, strict=True) if label == source
        )
        for source in kernel.sources
    ]


def decision_loss(kernel: SharedBayesKernel, weights: FloatArray) -> float:
    masses = class_mass(kernel, weights)
    total = fsum(masses)
    return min(total - max(masses), kernel.settings.unsure_cost * total)


def enumerate_reading_value(
    kernel: SharedBayesKernel,
    weights: FloatArray,
    first: int,
    budget: int,
) -> float:
    first_choice = kernel.choices[first]
    read_cost = kernel.settings.read_cost
    wait_cost = kernel.settings.wait_cost_per_second
    value = len(first_choice.points) * read_cost + first_choice.second * wait_cost
    for first_result in range(kernel.bins.shape[-1]):
        after_first = weights * kernel.bins[first, :, first_result]
        best = decision_loss(kernel, after_first)
        for following, choice in enumerate(kernel.choices):
            if (
                not kernel.candidate_mask[following]
                or choice.second < first_choice.second
                or choice.second > kernel.settings.last_second
                or len(choice.points) + len(first_choice.points) > budget
                or not kernel.keys[first].isdisjoint(kernel.keys[following])
            ):
                continue
            next_cost = (
                len(choice.points) * read_cost + (choice.second - first_choice.second) * wait_cost
            )
            candidate = fsum(float(weight) for weight in after_first) * next_cost
            candidate += fsum(
                decision_loss(kernel, after_first * kernel.bins[following, :, result])
                for result in range(kernel.bins.shape[-1])
            )
            best = min(best, candidate)
        value += best
    return value


def entropy(probabilities: list[float]) -> float:
    return -fsum(probability * log(probability) for probability in probabilities if probability > 0)


def enumerate_ranking(
    kernel: SharedBayesKernel,
    weights: FloatArray,
    index: int,
    policy: Policy,
) -> float:
    prior = class_mass(kernel, weights)
    likelihood = kernel.bins[index]
    labels = [path.source_class for path in kernel.paths for _ in range(kernel.factor_count)]
    gain = 0.0
    for outcome in range(likelihood.shape[1]):
        after = weights * likelihood[:, outcome]
        probability = fsum(float(weight) for weight in after)
        if probability == 0:
            continue
        posterior = [mass / probability for mass in class_mass(kernel, after)]
        if policy == Policy.INFORMATION_GAIN:
            gain += probability * (entropy(prior) - entropy(posterior))
        elif policy == Policy.EFFECXTIVE:
            gain += probability * (fsum(p * p for p in posterior) - fsum(p * p for p in prior))
        elif policy == Policy.MYOPIC_VALUE:
            gain += probability * decision_loss(kernel, weights) - decision_loss(kernel, after)
        elif policy == Policy.ECED:
            relative = [float(row[outcome] / max(row)) for row in likelihood]
            offset = max(ratio * ratio for ratio in relative)
            gain += probability * fsum(
                float(weights[left] * weights[right]) * (offset - relative[left] * relative[right])
                for left in range(len(weights))
                for right in range(left + 1, len(weights))
                if labels[left] != labels[right]
            )
        else:
            raise ValueError("The test defines only the four literature rankings.")
    choice = kernel.choices[index]
    cost = len(choice.points) * kernel.settings.read_cost
    cost += choice.second * kernel.settings.wait_cost_per_second
    return gain / cost


def test_shared_noise_and_missing_read_use_the_same_latent_posterior(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, check = shared_model
    assert kernel.factor_count == 3
    assert check.noise[NoiseModel.SHARED][1, 2] > 0
    np.testing.assert_allclose(
        np.diag(check.noise[NoiseModel.SHARED]),
        np.diag(check.noise[NoiseModel.TOGETHER]),
        rtol=0,
        atol=1e-14,
    )
    log_weights = kernel.initial_log_weights()
    expected = kernel.prior.copy()
    for index, reading in ((1, 0.85), (2, -0.9)):
        expected *= np.asarray(
            [
                exp(-((reading - mean) ** 2) / (2 * kernel.spread[index] ** 2))
                for mean in kernel.means[:, index]
            ]
        )
        expected /= fsum(float(weight) for weight in expected)
        log_weights = kernel.observe(log_weights, index, reading)
    np.testing.assert_allclose(kernel.weights(log_weights), expected, rtol=1e-13, atol=1e-15)
    after_missing = kernel.observe(log_weights, 4, None)
    np.testing.assert_allclose(kernel.weights(after_missing), expected, rtol=1e-13, atol=1e-15)
    assert kernel.source_posterior(after_missing) == pytest.approx(
        dict(zip(kernel.sources, class_mass(kernel, expected), strict=True)),
        abs=1e-14,
    )


@pytest.mark.parametrize("budget", [1, 2, 3])
def test_two_step_values_match_enumerating_reading_outcomes(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
    budget: int,
) -> None:
    kernel, _ = shared_model
    weights = kernel.weights(kernel.initial_log_weights())
    allowed = kernel.allowed(frozenset(), 0, budget)
    indexes, values, stop_risk = kernel.action_values(weights, allowed, 0, budget)
    expected = [enumerate_reading_value(kernel, weights, int(index), budget) for index in indexes]
    np.testing.assert_allclose(values, expected, rtol=0, atol=2e-14)
    assert stop_risk == pytest.approx(decision_loss(kernel, weights), abs=1e-14)
    if budget > 1:
        _, one_read, _ = kernel.action_values(weights, allowed, 0, budget, look_ahead=False)
        assert min(values) < min(one_read) - 0.05


@pytest.mark.parametrize(
    "policy",
    [Policy.ECED, Policy.EFFECXTIVE, Policy.INFORMATION_GAIN, Policy.MYOPIC_VALUE],
)
def test_literature_rankings_match_enumerated_class_probabilities(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
    policy: Policy,
) -> None:
    kernel, _ = shared_model
    weights = kernel.weights(kernel.observe(kernel.initial_log_weights(), 1, 0.85))
    indexes = np.array([1, 2, 3, 4], dtype=int)
    actual = kernel.ranking_scores(weights, indexes, 0, policy)
    expected = [enumerate_ranking(kernel, weights, int(index), policy) for index in indexes]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_action_limits_check_wait_time_point_cost_and_repeated_points(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, _ = shared_model
    allowed = kernel.allowed(frozenset({(0, "room_temperature")}), 0, 1)
    assert np.flatnonzero(allowed).tolist() == [2, 4]
    np.testing.assert_allclose(kernel.action_costs(0)[[2, 3, 4]], [0.015, 0.03, 0.033])
    assert not kernel.search.can_follow[1, 1]
    assert not kernel.search.can_follow[1, 3]
    assert kernel.search.can_follow[1, 4]
    assert not kernel.allowed(frozenset(), 301, 1).any()
    assert not kernel.allowed(frozenset(), 0, 0).any()


@pytest.mark.parametrize(
    ("share", "cutoff", "chosen"),
    [
        (0.75, 0.75, None),
        (0.75 + 0.5e-12, 0.75, None),
        (0.75 + 2e-12, 0.75, "normal"),
        (0.9, 0.75, "normal"),
        (1.0, 1.0, None),
    ],
)
def test_source_cutoff_keeps_an_unconfirmed_answer_and_its_posterior(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
    share: float,
    cutoff: float,
    chosen: str | None,
) -> None:
    kernel, _ = shared_model
    labels = [path.source_class for path in kernel.paths for _ in range(kernel.factor_count)]
    weights = np.array(
        [(share if label == "normal" else 1 - share) / labels.count(label) for label in labels]
    )
    log_weights = np.full(len(weights), -np.inf)
    positive = weights > 0
    log_weights[positive] = np.log(weights[positive])
    decision = kernel.source_decision(log_weights, cutoff)
    assert decision["chosen_source"] == chosen
    assert decision["top_source"] == "normal"
    assert decision["source_share"] == pytest.approx(share, abs=1e-14)
    assert fsum(decision["posterior"].values()) == pytest.approx(1.0)


def test_analysis_plan_matches_the_declared_study() -> None:
    path = Path(__file__).resolve().parents[4] / "evaluation/appleworm/analysis_plan.json"
    validate_analysis_plan(read_object(path))


@pytest.mark.parametrize(
    ("section", "field", "changed_value"),
    [
        ("design", "fault_episodes", 179),
        ("design", "worlds", ["baseline"]),
        ("design", "budgets", [4, 6]),
        ("design", "policies", ["expected_loss"]),
        ("primary_family", "budget", 4),
        ("primary_family", "test", "one-sided exact McNemar"),
        ("primary_family", "multiplicity", "no adjustment"),
        ("bootstrap", "replicates", 1000),
        ("bootstrap", "seed", 19731),
        ("bootstrap", "strata", ["layout"]),
        ("bootstrap", "interval", "pointwise 5th and 95th percentile"),
    ],
)
def test_analysis_plan_rejects_settings_the_analysis_would_not_use(
    section: str, field: str, changed_value: object
) -> None:
    path = Path(__file__).resolve().parents[4] / "evaluation/appleworm/analysis_plan.json"
    plan = read_object(path)
    plan[section][field] = changed_value
    with pytest.raises(ValueError, match="analysis plan differs"):
        validate_analysis_plan(plan)
