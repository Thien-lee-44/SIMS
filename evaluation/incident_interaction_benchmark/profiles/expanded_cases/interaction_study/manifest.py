"""Versioned offline plan and a conditional, unapproved future cost ceiling."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import (
    ACTIONS_PER_TURN,
    CALL_RESERVE,
    FIXED_ROLES,
    INPUT_TOKEN_LIMIT,
    MEMORY_BYTE_LIMIT,
    MODEL,
    MODEL_TURN_LIMIT,
    OUTPUT_TOKEN_LIMIT,
    PICO_USD,
    REASONING_EFFORT,
    SERVICE_TIER,
    Arm,
)
from .core_adapter import CORE_ARCHIVE_SHA256, verify_core
from .tool_budget import INFORMATION_CALL_LIMIT, REPORTING_CALL_LIMIT

PLAN_VERSION = "interaction-separated-budgets"
VARIANT_COUNT = 4
FAMILY_COUNT = 2
REPEATS = 1
SOURCE_REVISION = "f9066c8b57f526bc6ea72bd171d7df93a31effea"
DESIGN_SHA256 = "ef38494fedd51d6810a5d79f1a9e1ca1aff1b0770f9320a0d87056640a340858"


def build_manifest(root: Path) -> dict[str, object]:
    core_hashes = verify_core(root)
    if (
        hashlib.sha256(
            (root / "inputs" / "sims-interactive-benchmark.zip").read_bytes()
        ).hexdigest()
        != DESIGN_SHA256
    ):
        raise ValueError("Design archive digest mismatch")
    arms = tuple(Arm)
    rows = []
    for variant in range(1, VARIANT_COUNT + 1):
        # Cyclic order gives every arm each execution position once.
        order = arms[variant - 1 :] + arms[: variant - 1]
        for arm in order:
            rows.append(
                {
                    "episode_id": f"development-{variant:02d}-{arm.value.lower()}",
                    "family": "development-family-02" if variant == 4 else "development-family-01",
                    "variant": variant,
                    "repeat": REPEATS,
                    "split": "development",
                    "arm": arm.value,
                }
            )
    calls = len(rows) * MODEL_TURN_LIMIT
    return {
        "version": PLAN_VERSION,
        "mode": "scripted_offline",
        "paid_authorized": False,
        "source_revision_for_mapping_only": SOURCE_REVISION,
        "design_archive_sha256": DESIGN_SHA256,
        "core_archive_sha256": CORE_ARCHIVE_SHA256,
        "core_files_sha256": core_hashes,
        "runner_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "interaction_study").glob("*.py"))
        },
        "family_count": FAMILY_COUNT,
        "variant_count": VARIANT_COUNT,
        "episodes": rows,
        "settings": {
            "model": MODEL,
            "service_tier": SERVICE_TIER,
            "reasoning_effort": REASONING_EFFORT,
            "max_output_tokens": OUTPUT_TOKEN_LIMIT,
        },
        "budget": {
            "model_turns_per_episode": MODEL_TURN_LIMIT,
            "preselected_actions_per_reply": ACTIONS_PER_TURN,
            "information_calls_per_episode": INFORMATION_CALL_LIMIT,
            "reporting_calls_per_episode": REPORTING_CALL_LIMIT,
            "tool_calls_per_episode": INFORMATION_CALL_LIMIT + REPORTING_CALL_LIMIT,
            "scenario_horizon_seconds": 120,
            "memory_bytes": MEMORY_BYTE_LIMIT,
            "input_token_limit_pending_provider_preflight": INPUT_TOKEN_LIMIT,
        },
        "fixed_roles": [role.value for role in FIXED_ROLES],
        "future_pilot_estimate": {
            "maximum_calls": calls,
            "per_call_reserve_pico_usd": CALL_RESERVE,
            "maximum_pico_usd": calls * CALL_RESERVE,
            "maximum_usd": calls * CALL_RESERVE / PICO_USD,
            "approval": "not_granted_for_this_benchmark",
            "conditional_on": "Exact provider request/schema preflight must pass after new authorization; the SDK adapter defaults to no network.",
        },
        "clocks": {
            "scenario": "core tool cost and explicit waits only",
            "wall": "monotonic elapsed; never fed back as scenario time",
            "arrival": "record received_second checked before use",
        },
        "limitations": [
            "two synthetic development families; four cases",
            "healthy no-incident control is synthetic",
            "no actual incident channel",
            "no production DT or AppleWorm adapter",
            "no physical detector validation",
            "no provider token count or settled usage",
            "scripted checks do not measure provider input tokens",
            "no model-quality conclusion",
        ],
    }
