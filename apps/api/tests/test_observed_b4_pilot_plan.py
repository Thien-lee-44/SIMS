"""The durable B4 pilot freezes a reviewed, paired subset without relaxing validation."""

from collections import Counter

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments.observed_native_plan import (
    ObservedNativePlan,
    apply_dev30_b4_pilot_scope,
    build_observed_plans,
    dev30_campaign_scope,
    load_dev30_catalog,
    validate_observed_plans,
)


def test_frozen_b4_pilot_requires_exact_paired_catalog_scope() -> None:
    template = observed_template()
    assert dev30_campaign_scope(template.suite_id) == "dev30"
    scoped = apply_dev30_b4_pilot_scope(template)
    assert apply_dev30_b4_pilot_scope(scoped) == scoped
    assert dev30_campaign_scope(scoped.suite_id) == "dev30-b4-pilot-r1"
    plans = build_observed_plans(ROOT, scoped)
    expected = {
        "fire-corridor-smoke-01.clean",
        "equipment-ups-power-01.missing",
        "equipment-coupled-power-cooling-01.conflicting",
    }
    case_indices = {case.case_id: i for i, case in enumerate(load_dev30_catalog(ROOT), start=1)}
    for condition, plan in zip(("on", "off"), plans, strict=True):
        assert Counter(config.configuration for config in plan.configs) == dict.fromkeys(
            ("B1", "B2", "B3", "B4"), 3
        )
        assert {config.scenario.scenario_instance_id for config in plan.configs} == expected
        for config in plan.configs:
            position = case_indices[config.scenario.scenario_instance_id]
            assert config.config_id.startswith(f"dev30-{condition}-case{position}-")
            if config.configuration == "B4":
                assert config.reference_b3 in plan.configs

    missing = ObservedNativePlan.model_validate({
        **plans[0].model_dump(),
        "configs": plans[0].configs[:-1],
    })
    with pytest.raises(ValueError, match="every case/repetition/B1-B4 cell"):
        validate_observed_plans(ROOT, (missing, plans[1]))

    with pytest.raises(ValueError, match="frozen B4 pilot scope"):
        build_observed_plans(ROOT, scoped.model_copy(update={"dt_off_batch_id": template.dt_off_batch_id}))
