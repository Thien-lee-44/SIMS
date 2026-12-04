"""Check which role settings differ between B3 and B4."""

from dataclasses import dataclass
from typing import Literal

from incident_platform.persistence.adaptive.adaptive_run_records import AdaptiveAdmissionProfile
from incident_platform.persistence.roles.shared_verifier_run_records import NeutralRoleProfile


@dataclass(frozen=True)
class B3B4RoleParity:
    """The result of comparing role settings."""

    status: Literal["shared_resources_equal", "not_comparable"]
    mismatched_fields: tuple[str, ...]


def check_b3_b4_role_parity(
    b3: NeutralRoleProfile, b4: AdaptiveAdmissionProfile
) -> B3B4RoleParity:
    """Compare the model, prompts, sources, checks and limits, ignoring only the profile IDs."""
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
