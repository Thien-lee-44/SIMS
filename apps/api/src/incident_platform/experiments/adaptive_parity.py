"""Fail-closed B3/B4 role-resource preflight; not an experimental comparison.

#128 Phase A and #98 share the exact accepted neutral five-role profile. This
does not introduce B4 into config6, a benchmark runner, or a controlled schema.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.persistence.adaptive_records import AdaptiveAdmissionProfile
from incident_platform.persistence.neutral_role_records import NeutralRoleProfile


@dataclass(frozen=True)
class B3B4RoleParity:
    """Structural resource equality only, never permission to publish a paired result."""

    status: Literal["shared_resources_equal", "not_comparable"]
    mismatched_fields: tuple[str, ...]


def check_b3_b4_role_parity(
    b3: NeutralRoleProfile, b4: AdaptiveAdmissionProfile
) -> B3B4RoleParity:
    """Compare actual effective role resources, not declared IDs or run outcomes.

    The B4-owned profile embeds the original B3 neutral role-execution profile;
    only its standalone profile_id is a local identifier, not a shared resource.
    Every other field is compared, including model/settings, five role prompts
    and projections, source-tool policy, SOP/DT selection, verifier, validator,
    and physical call/time limits. New fields default to a mismatch unless the
    same effective value is retained. This does not check live source ownership,
    scenario, gold, trace coverage or independent run/config provenance.
    """
    b3_fields = b3.model_dump(mode="json")
    b4_fields = b4.episode.model_dump(mode="json")
    names = (set(b3_fields) | set(b4_fields)) - {"profile_id"}
    missing = object()
    mismatches = tuple(
        sorted(
            name
            for name in names
            if b3_fields.get(name, missing) != b4_fields.get(name, missing)
        )
    )
    return B3B4RoleParity(
        status="not_comparable" if mismatches else "shared_resources_equal",
        mismatched_fields=mismatches,
    )
