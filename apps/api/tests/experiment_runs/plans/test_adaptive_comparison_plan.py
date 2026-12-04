"""An adaptive comparison uses a fixed list of cases and both Digital Twin choices."""

from collections import Counter

import pytest
from workflow_plan_setup import ROOT, observed_template

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.experiments.inputs.build_plan import (
    ObservedNativePlan,
    build_observed_plans,
    read_campaign_scope,
    select_b4_check_cases,
    validate_observed_plans,
)
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_CONDITIONS


def test_adaptive_comparison_requires_the_complete_pair_list() -> None:
    template = observed_template()
    assert read_campaign_scope(template.suite_id) == "all_cases"
    scoped = select_b4_check_cases(template)
    assert select_b4_check_cases(scoped) == scoped
    assert read_campaign_scope(scoped.suite_id) == "b4_case_check"
    plans = build_observed_plans(ROOT, scoped)
    expected = {
        "smoke-in-corridor-complete-evidence",
        "backup-power-fault-missing-evidence",
        "power-and-cooling-faults-conflicting-evidence",
    }
    for condition, plan in zip(DIGITAL_TWIN_CONDITIONS, plans, strict=True):
        assert Counter(config.configuration for config in plan.configs) == dict.fromkeys(
            (B1, B2, B3, B4), 3
        )
        assert {config.scenario.scenario_instance_id for config in plan.configs} == expected
        for config in plan.configs:
            case_id = config.scenario.scenario_instance_id
            assert config.config_id == (
                f"dt-{condition}-{case_id}-repeat-{config.repetition_index}-"
                f"{config.configuration.lower()}"
            )
            assert "reference_b3" not in config.model_dump()

    missing = ObservedNativePlan.model_validate({
        **plans[0].model_dump(),
        "configs": plans[0].configs[:-1],
    })
    with pytest.raises(ValueError, match="each selected case, repeat and workflow"):
        validate_observed_plans(ROOT, (missing, plans[1]))

    with pytest.raises(ValueError, match="the suite and batches must use the same set of B4 check cases"):
        build_observed_plans(ROOT, scoped.model_copy(update={"dt_off_batch_id": template.dt_off_batch_id}))
