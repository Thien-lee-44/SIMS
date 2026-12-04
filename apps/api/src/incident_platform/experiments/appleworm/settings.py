"""Shared choices and costs for the paired observation study."""

from enum import StrEnum


class Policy(StrEnum):
    APPLEWORM = "expected_loss"
    ECED = "eced_per_cost"
    EFFECXTIVE = "effecxtive"
    INFORMATION_GAIN = "information_gain_per_cost"
    MYOPIC_VALUE = "myopic_value_per_cost"


class DepthPolicy(StrEnum):
    ONE_STEP = "one_step"
    TWO_STEPS = "two_steps"
    ONE_STEP_SHARED_STOP = "one_step_shared_stop"


class World(StrEnum):
    BASELINE = "baseline"
    CORRELATION = "correlation_only"
    MISSING = "missing"
    BOTH = "both"


class NoiseModel(StrEnum):
    INDEPENDENT = "independent"
    SEPARATE = "calibrated_separately"
    TOGETHER = "calibrated_together"
    SHARED = "one_shared_error"


POLICIES = tuple(Policy)
DEPTH_POLICIES = tuple(DepthPolicy)
DEPTH_HORIZONS: dict[str, tuple[int, int]] = {
    DepthPolicy.ONE_STEP: (1, 1),
    DepthPolicy.TWO_STEPS: (2, 2),
    DepthPolicy.ONE_STEP_SHARED_STOP: (1, 2),
}
WORLDS = {
    World.BASELINE: (0.1, 0.11),
    World.CORRELATION: (0.8, 0.11),
    World.MISSING: (0.1, 0.23),
    World.BOTH: (0.8, 0.23),
}
BUDGETS = (4, 6, 8)
DEFAULT_DEADLINE_SECONDS = 600
DEFAULT_REJECT_COST = 0.25
DEFAULT_READ_COST = 0.015
DEFAULT_WAIT_COST_PER_SECOND = 0.00006
DEFAULT_SOURCE_CUTOFF = 0.75
SENSITIVITY_SOURCE_CUTOFF = 0.90
DEFAULT_ROOM_WATCH_THRESHOLD = 0.20
MISSED_ROOM_COST = 1.0
EXTRA_ROOM_COST = 0.25
PAIR_BATCH_SIZE = 48
COMPARISON_TOLERANCE = 1e-12
SHARED_FACTOR_NODES = 3
MINIMUM_VARIANCE_FRACTION = 1e-8
FACTOR_FIT_SEED = 0

# This score is also checked without division by action cost.
ECED_WITHOUT_COST = "eced"
EPISODE_COUNT = 216
FAULT_EPISODE_COUNT = 180
NORMAL_EPISODE_COUNT = 36
BOOTSTRAP_REPETITIONS = 5000
BOOTSTRAP_SEED = 2026120599
