"""B3/B4 actual-input comparability preflight for #128 and #98.

An equal hash is necessary but not sufficient. This opt-in read-only check
compares the frozen B3 run configuration selected for the pair to the
original B3 template embedded in native B4, then checks the five-role
physical resources. It never judges outcome quality, publishes a paired
result, or silently changes an existing v6 artifact.
"""

from dataclasses import dataclass
from typing import Literal

import rfc8785
from pydantic import JsonValue

from incident_platform.experiments.adaptive_parity import check_b3_b4_role_parity
from incident_platform.experiments.b4_native_records import B4NativeConfigV7
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
)
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6


@dataclass(frozen=True)
class B3B4ComparisonPreflight:
    status: Literal["resources_comparable", "not_comparable"]
    mismatched_factors: tuple[str, ...]
    research_status: Literal["unverified"] = "unverified"


def _equal(left: JsonValue, right: JsonValue) -> bool:
    """Canonical values, not just separately asserted hash strings."""
    return rfc8785.dumps(left) == rfc8785.dumps(right)


def inspect_b3_b4_comparability(
    b3: ExperimentConfigV6,
    b4: B4NativeConfigV7,
) -> B3B4ComparisonPreflight:
    """Read-only common-factor comparison; no metric or gold is consumed.

    Compare *both* the effective values and their separately versioned
    identities. The only intentionally different factor is orchestration.
    A failed preflight retains all original attempts but forbids a
    B3-vs-B4 paired performance claim.
    """
    candidate = ExperimentConfigV6.model_validate(b3)
    adaptive = B4NativeConfigV7.model_validate(b4)
    frozen = adaptive.reference_b3
    frozen_roles = frozen.configuration_specific
    if not isinstance(frozen_roles, FixedRoleConfigurationV6):
        raise TypeError("B4 reference requires an original B3 role profile")
    mismatches: set[str] = set()
    if candidate.configuration != "B3":
        mismatches.add("configuration")
    if not isinstance(candidate.configuration_specific, FixedRoleConfigurationV6):
        mismatches.add("five_roles")
    if (
        not isinstance(candidate.config_hash, ConfigHashV6)
        or candidate.config_hash != config_hash_v6(candidate)
    ):
        mismatches.add("b3_config_hash")
    if (
        not isinstance(candidate.shared_factors_fingerprint, SharedHashV6)
        or candidate.shared_factors_fingerprint != shared_hash_v6(candidate)
    ):
        mismatches.add("shared_factors_fingerprint")
    for name in (
        "suite_id", "batch_id", "batch_kind", "repetition_index",
        "common_factors", "scenario", "randomness",
    ):
        if not _equal(
            getattr(candidate, name).model_dump(mode="json")
            if hasattr(getattr(candidate, name), "model_dump") else getattr(candidate, name),
            getattr(frozen, name).model_dump(mode="json")
            if hasattr(getattr(frozen, name), "model_dump") else getattr(frozen, name),
        ):
            mismatches.add(name)
    if candidate.shared_factors_fingerprint != adaptive.shared_factors_fingerprint:
        mismatches.add("shared_factors_fingerprint")
    if isinstance(candidate.configuration_specific, FixedRoleConfigurationV6):
        if not _equal(
            candidate.configuration_specific.initial_state_declarations.model_dump(mode="json"),
            frozen_roles.initial_state_declarations.model_dump(mode="json"),
        ):
            mismatches.add("initial_state_declarations")
        parity = check_b3_b4_role_parity(
            candidate.configuration_specific.profile,
            adaptive.workflow_profile.adaptive,
        )
        mismatches.update(f"role.{field}" for field in parity.mismatched_fields)
    return B3B4ComparisonPreflight(
        status="not_comparable" if mismatches else "resources_comparable",
        mismatched_factors=tuple(sorted(mismatches)),
    )
