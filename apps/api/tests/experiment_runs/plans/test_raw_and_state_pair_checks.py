import pytest
from batch_cases import selected_config

from incident_platform.contracts.baselines import B1, B2
from incident_platform.experiments.inputs.benchmark_plan import BenchmarkPlan
from incident_platform.experiments.inputs.paired_checks import (
    preflight_paired_b1_b2,
)


def pair() -> tuple[BenchmarkPlan, tuple[str, str, str, str]]:
    b1, _ = selected_config(B1)
    b2, _ = selected_config(B2)
    plan = BenchmarkPlan(
        policy_version="matched-run-plan",
        configs=(b1, b2),
    )
    scenario = (
        b1.scenario.scenario_id,
        b1.scenario.scenario_input_id,
        b1.scenario.scenario_instance_id,
        b1.scenario.evidence_variant,
    )
    return plan, scenario


def test_exact_pair_reports_call_and_token_limits_without_dispatch() -> None:
    plan, scenario = pair()
    result = preflight_paired_b1_b2(
        plan,
        expected_scenarios=(scenario,),
        expected_repetitions=(1,),
    )

    resources = plan.configs[0].common_factors.resources
    assert result.planned_attempts == 2
    assert result.scenario_count == result.repetition_count == 1
    assert result.maximum_llm_calls == 2 * resources.max_calls
    assert result.maximum_tool_requests == (
        2 * resources.max_calls * resources.max_tools_per_call
    )
    assert result.cells[0].b1_config_id == plan.configs[0].config_id
    assert result.cells[0].b2_config_id == plan.configs[1].config_id


def test_missing_arm_and_unreviewed_matrix_fail_closed() -> None:
    plan, scenario = pair()
    one_arm = BenchmarkPlan(
        policy_version="matched-run-plan",
        configs=(plan.configs[0],),
    )
    with pytest.raises(ValueError, match="exactly B1 and B2"):
        preflight_paired_b1_b2(
            one_arm,
            expected_scenarios=(scenario,),
            expected_repetitions=(1,),
        )

    with pytest.raises(ValueError, match="reviewed cells"):
        preflight_paired_b1_b2(
            plan,
            expected_scenarios=(
                (
                    plan.configs[0].scenario.scenario_id,
                    plan.configs[0].scenario.scenario_input_id,
                    "other",
                    plan.configs[0].scenario.evidence_variant,
                ),
            ),
            expected_repetitions=(1,),
        )


@pytest.mark.parametrize("identity_field", ["config_hash", "comparison_inputs_hash"])
def test_wrong_comparison_hash_blocks_pairing(identity_field: str) -> None:
    plan, scenario = pair()
    config = plan.configs[0]
    stale = getattr(config, identity_field).model_copy(update={"value": "0" * 64})
    changed = config.model_copy(update={identity_field: stale})
    forged = BenchmarkPlan(
        policy_version=plan.policy_version,
        configs=(changed, plan.configs[1]),
    )

    with pytest.raises(ValueError, match="exact configuration identities"):
        preflight_paired_b1_b2(
            forged,
            expected_scenarios=(scenario,),
            expected_repetitions=(1,),
        )


@pytest.mark.parametrize("repetitions", [(), (0,), (2, 1), (1, 1)])
def test_repetition_declaration_is_explicit_and_ordered(
    repetitions: tuple[int, ...],
) -> None:
    plan, scenario = pair()
    with pytest.raises(ValueError, match="ordered distinct positive repetitions"):
        preflight_paired_b1_b2(
            plan,
            expected_scenarios=(scenario,),
            expected_repetitions=repetitions,
        )
