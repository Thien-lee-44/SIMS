"""Checks for complete episode pairing and the direction of depth differences."""

from __future__ import annotations

import pytest

from incident_platform.experiments.appleworm.depth_summary import (
    _check_horizons,
    _paired_test,
)
from incident_platform.experiments.appleworm.files import Record
from incident_platform.experiments.appleworm.settings import (
    DEPTH_HORIZONS,
    DEPTH_POLICIES,
    DepthPolicy,
    World,
)
from incident_platform.experiments.appleworm.summary import (
    CELLS,
    FLAG_FIELDS,
    METRICS,
    NUMERIC_FIELDS,
    PRIMARY_BUDGET,
    Metadata,
    ResultIndex,
    pack,
    validate,
)


def _episode_grid() -> list[Record]:
    rows: list[Record] = []
    for world, budget in CELLS:
        for policy in DEPTH_POLICIES:
            rows.append(
                {
                    **dict.fromkeys(NUMERIC_FIELDS, 0),
                    **dict.fromkeys(FLAG_FIELDS, False),
                    "episode_id": "office_fan_stopped",
                    "world": world,
                    "budget": budget,
                    "policy": policy,
                    "ranking_horizon_steps": DEPTH_HORIZONS[policy][0],
                    "stop_horizon_steps": DEPTH_HORIZONS[policy][1],
                    "layout": "office",
                    "layout_split": "reference",
                    "handler": "supply",
                    "mechanism": "fan_stopped",
                    "expected_source": "fan_loss",
                    "is_fault": True,
                    "normal_variant": None,
                    "fault_applied_to_initial_query_sample": True,
                    "sensor_bias_unobservable_in_query_window": False,
                    "sensor_bias_unobservable_in_passive_and_query_window": False,
                    "injected_strength": 0.5,
                    "chosen_source": None,
                    "chosen_source_090": None,
                    "commit_seconds": None,
                    "undecided": True,
                    "undecided_090": True,
                }
            )
    return rows


def test_depth_grid_keeps_all_three_arms_and_twelve_cells() -> None:
    rows = _episode_grid()
    _check_horizons(rows)
    indexed, metadata, normal_sources = validate(rows, 1, (), policies=DEPTH_POLICIES)
    ids, values, commits = pack(indexed, metadata, normal_sources, policies=DEPTH_POLICIES)
    assert ids == ["office_fan_stopped"]
    assert len(indexed) == 36
    assert values.shape == (1, 12, 3, len(METRICS))
    assert commits.shape == (1, 12, 3, 2)


def test_depth_grid_rejects_a_missing_arm_result() -> None:
    rows = _episode_grid()
    with pytest.raises(ValueError, match="no missing-arm exclusion"):
        validate(rows[:-1], 1, (), policies=DEPTH_POLICIES)


def test_depth_record_rejects_a_different_stop_horizon() -> None:
    rows = _episode_grid()
    rows[0]["stop_horizon_steps"] = 2
    with pytest.raises(ValueError, match="saved search depth differs"):
        _check_horizons(rows)


def test_depth_difference_counts_whole_episodes_and_uses_one_minus_two() -> None:
    names = ("fan_fault", "room_fault", "branch_fault", "sensor_fault")
    metadata: Metadata = {name: {"is_fault": True} for name in names}
    indexed: ResultIndex = {}
    for episode, one_correct, two_correct in zip(
        names, (True, True, True, False), (False, False, False, True), strict=True
    ):
        indexed[(episode, World.BASELINE, PRIMARY_BUDGET, DepthPolicy.ONE_STEP)] = {
            "correct": one_correct
        }
        indexed[(episode, World.BASELINE, PRIMARY_BUDGET, DepthPolicy.TWO_STEPS)] = {
            "correct": two_correct
        }
    intervals = [
        {
            "world": World.BASELINE,
            "budget": PRIMARY_BUDGET,
            "population": "fault",
            "subgroup_type": "overall",
            "metric": "correct",
            "policy": DepthPolicy.ONE_STEP,
            "ci_low": -0.25,
            "ci_high": 1.0,
        }
    ]
    result = _paired_test(indexed, metadata, DepthPolicy.ONE_STEP, intervals)
    assert result["n_episodes"] == 4
    assert result["one_step_only_correct"] == 3
    assert result["two_steps_only_correct"] == 1
    assert result["difference_one_minus_two"] == 0.5
    assert result["difference_percentage_points"] == 50.0
    assert result["p_exact_mcnemar_two_sided"] == 0.625
    assert result["ci_low"] == -0.25
    assert result["ci_high"] == 1.0
