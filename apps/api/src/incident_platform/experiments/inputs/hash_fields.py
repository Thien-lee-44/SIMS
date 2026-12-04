"""Choose the fields used to check experiment inputs and saved settings."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue


def select_saved_run_fields(config_data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {key: config_data[key] for key in (
        "common_factors", "scenario", "configuration", "configuration_specific", "randomness",
    )}


def select_comparison_fields(
    common: dict[str, JsonValue], scenario: JsonValue, seed_policy: JsonValue,
) -> dict[str, JsonValue]:
    # Include the seed policy in the comparison hash via the inference settings.
    # Copy the two changed levels so the caller keeps the original data.
    inference = cast(dict[str, JsonValue], common["inference"])
    return {
        "common_factors": {**common, "inference": {**inference, "seed_policy": seed_policy}},
        "scenario": scenario,
    }
