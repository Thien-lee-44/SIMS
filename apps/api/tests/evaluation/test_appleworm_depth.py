"""Check reading depth separately from the shared model and decision costs."""

from math import fsum

import numpy as np
import pytest
from numpy.typing import NDArray
from test_appleworm_comparison import build_shared_model, decision_loss

from incident_platform.experiments.appleworm.calibration import SourceCheck
from incident_platform.experiments.appleworm.settings import DepthPolicy, Policy
from incident_platform.experiments.appleworm.shared_bayes import SharedBayesKernel

FloatArray = NDArray[np.float64]


@pytest.fixture
def shared_model() -> tuple[SharedBayesKernel, SourceCheck]:
    return build_shared_model()


def enumerate_one_step(
    kernel: SharedBayesKernel, weights: FloatArray, index: int, second: int
) -> float:
    choice = kernel.choices[index]
    read_cost = len(choice.points) * kernel.settings.read_cost
    wait_cost = (choice.second - second) * kernel.settings.wait_cost_per_second
    return read_cost + wait_cost + fsum(
        decision_loss(kernel, weights * kernel.bins[index, :, outcome])
        for outcome in range(kernel.bins.shape[-1])
    )


def test_one_step_values_include_every_outcome_without_a_following_read(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, _ = shared_model
    weights = np.arange(1, kernel.state_count + 1, dtype=float)
    weights /= weights.sum()
    allowed = kernel.allowed(frozenset(), 0, 2)
    indexes, values, stop_risk = kernel.action_values(
        weights, allowed, 0, 2, look_ahead=False
    )
    expected = [enumerate_one_step(kernel, weights, int(index), 0) for index in indexes]
    assert np.all(kernel.bins[indexes, :, -1] > 0)
    np.testing.assert_allclose(values, expected, rtol=0, atol=2e-14)
    assert stop_risk == pytest.approx(decision_loss(kernel, weights), abs=1e-14)


def test_pair_information_changes_stopping_when_one_read_cannot_separate_sources(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, _ = shared_model
    log_weights = kernel.initial_log_weights()
    allowed = kernel.allowed(frozenset(), 0, 2)
    one_step = kernel.plan(log_weights, allowed, 0, 2, DepthPolicy.ONE_STEP)
    two_steps = kernel.plan(log_weights, allowed, 0, 2, DepthPolicy.TWO_STEPS)
    shared_stop = kernel.plan(log_weights, allowed, 0, 2, DepthPolicy.ONE_STEP_SHARED_STOP)

    assert one_step.selected_index is None
    assert one_step.continuation_risk is not None
    assert one_step.continuation_risk > one_step.stop_risk
    assert two_steps.selected_index is not None
    assert two_steps.continuation_risk is not None
    assert two_steps.continuation_risk < two_steps.stop_risk
    assert shared_stop.selected_index is not None
    assert shared_stop.recommended_index == one_step.recommended_index
    assert shared_stop.continuation_risk is not None
    assert shared_stop.continuation_risk < shared_stop.stop_risk


def test_one_remaining_read_gives_the_same_values_and_plan_at_both_depths(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, _ = shared_model
    log_weights = kernel.observe(kernel.initial_log_weights(), 1, 0.85)
    weights = kernel.weights(log_weights)
    allowed = kernel.allowed(frozenset({(0, "room_temperature")}), 0, 1)
    one_indexes, one_values, one_risk = kernel.action_values(
        weights, allowed, 0, 1, look_ahead=False
    )
    two_indexes, two_values, two_risk = kernel.action_values(weights, allowed, 0, 1)
    np.testing.assert_array_equal(one_indexes, two_indexes)
    np.testing.assert_allclose(one_values, two_values, rtol=0, atol=2e-14)
    assert one_risk == pytest.approx(two_risk, abs=1e-14)

    one_step = kernel.plan(log_weights, allowed, 0, 1, DepthPolicy.ONE_STEP)
    two_steps = kernel.plan(log_weights, allowed, 0, 1, DepthPolicy.TWO_STEPS)
    assert one_step.selected_index == two_steps.selected_index
    assert one_step.recommended_index == two_steps.recommended_index
    assert one_step.continuation_risk == pytest.approx(two_steps.continuation_risk)


def test_additive_one_step_cost_can_choose_differently_from_value_per_cost(
    shared_model: tuple[SharedBayesKernel, SourceCheck],
) -> None:
    kernel, _ = shared_model
    by_name = {choice.name: index for index, choice in enumerate(kernel.choices)}
    earlier = by_name["current_temperature"]
    later = by_name["later_temperature"]
    first_source = kernel.source_rows[0].astype(bool)
    missing = kernel.settings.missing_read_chance
    for index, accuracy in ((earlier, 0.79), (later, 0.82)):
        kernel.bins[index] = 0
        kernel.bins[index, :, 0] = np.where(first_source, accuracy, 1 - accuracy) * (1 - missing)
        kernel.bins[index, :, 1] = np.where(first_source, 1 - accuracy, accuracy) * (1 - missing)
        kernel.bins[index, :, -1] = missing
    allowed = np.zeros(len(kernel.choices), dtype=bool)
    allowed[[earlier, later]] = True
    log_weights = kernel.initial_log_weights()

    one_step = kernel.plan(log_weights, allowed, 0, 2, DepthPolicy.ONE_STEP)
    indexes = np.array([earlier, later], dtype=int)
    scores = kernel.ranking_scores(kernel.weights(log_weights), indexes, 0, Policy.MYOPIC_VALUE)
    assert one_step.selected_index == later
    assert int(indexes[np.argmax(scores)]) == earlier
