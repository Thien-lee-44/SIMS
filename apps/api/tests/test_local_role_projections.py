"""Two installed native role launchers share envelopes, not runtime identity."""

import pytest
from test_local_benchmark_cli import matched_proposal

from incident_platform.experiments.benchmark_config import SingleAgentConfigurationV6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.local_benchmark_transport import benchmark_projections
from incident_platform.experiments.local_fixed_role_profile import (
    PROFILE_ID,
    fixed_role_projections,
)


def test_roles_share_native_envelopes_but_keep_launcher_ids_and_order() -> None:
    legacy = fixed_role_projections()
    explicit = benchmark_projections(matched_proposal())
    actual = {(item.mode, item.role): item for item in explicit}
    assert all(item.mode in {"role", "neutral_verifier"} for item in legacy)
    assert legacy[-1].mode == "neutral_verifier"
    assert tuple(item.projection_id for item in legacy) == tuple(
        f"{PROFILE_ID}-{item.role}" for item in legacy
    )
    assert [item.projection_id for item in explicit] == sorted(
        item.projection_id for item in explicit
    )
    for item in legacy:
        current = actual[item.mode, item.role]
        if item.mode == "role":
            assert current.projection_id == f"common-role-{item.role}"
        else:
            assert current.projection_id == "common-neutral-verifier"
        assert item.model_dump(mode="json", exclude={"projection_id"}) == current.model_dump(
            mode="json", exclude={"projection_id"}
        )


def test_same_dispatch_key_with_conflicting_instructions_still_rejects() -> None:
    plan = matched_proposal()
    first = plan.configs[0]
    specific = first.configuration_specific
    assert isinstance(specific, SingleAgentConfigurationV6)
    # Two different repetitions may enter one plan. They nevertheless cannot
    # install different system envelopes under a single role/prompt key.
    second = first.model_copy(update={
        "config_id": first.config_id + "-other",
        "repetition_index": first.repetition_index + 1,
        "configuration_specific": specific.model_copy(update={
            "resources": specific.resources.model_copy(update={
                "instructions": specific.resources.instructions + " Different system instructions.",
            }),
        }),
    })
    other = FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=(first, second))
    with pytest.raises(ValueError, match="conflicting frozen instructions"):
        benchmark_projections(other)
