"""Full planned matrix and immutable comparison controls; no calls or outcome claims."""

from collections import Counter

import pytest
from observed_native_fixtures import ROOT, observed_plan_pair, observed_template

from incident_platform.experiments.observed_native_plan import (
    ObservedRepetition, build_observed_plans, read_observed_plans,
    validate_observed_plans, write_observed_plans,
)
from incident_platform.experiments.observed_native_records import (
    ObservedNativePlan, freeze_observed_config,
)
from incident_platform.experiments.records import FactorReference
from incident_platform.output.observed_context import observed_policy_version
from incident_platform.output.observed_verifier import observed_verifier_identity


def test_actual_plan_builder_covers_all_cases_baselines_conditions_and_preserves_sop():
    plans = observed_plan_pair()
    assert tuple(plan.configs[0].dt_condition for plan in plans) == ("on", "off")
    assert all(len(plan.configs) == 120 for plan in plans)
    for plan in plans:
        counts = Counter(config.configuration for config in plan.configs)
        assert counts == {"B1": 30, "B2": 30, "B3": 30, "B4": 30}
        assert len({config.scenario.scenario_instance_id for config in plan.configs}) == 30
        configs = {config.config_id: config for config in plan.configs}
        for config in plan.configs:
            assert config.common_factors.resources.source_profile.sop
            assert bool(config.common_factors.resources.source_profile.digital_twin) == (config.dt_condition == "on")
            if config.reference_b3 is not None:
                assert config.reference_b3 == configs[config.reference_b3.config_id]
                assert config.reference_b3.dt_condition == config.dt_condition
    validate_observed_plans(ROOT, plans)


def test_explicit_repetitions_remain_separate_from_the_dt_axis():
    template = observed_template()
    repetition = template.repetitions[0]
    template = template.model_copy(update={"repetitions": (
        repetition, ObservedRepetition(repetition_index=2, randomness=repetition.randomness),
    )})
    plans = build_observed_plans(ROOT, template)
    assert sum(len(plan.configs) for plan in plans) == 480
    assert all({config.repetition_index for config in plan.configs} == {1, 2} for plan in plans)


def test_plan_publication_round_trips_both_immutable_batches(tmp_path):
    plans = observed_plan_pair()
    destination = tmp_path / "campaign"
    write_observed_plans(destination, root=ROOT, plans=plans)
    assert read_observed_plans(destination) == plans
    with pytest.raises((ValueError, FileExistsError)):
        write_observed_plans(destination, root=ROOT, plans=plans)


def _change_one_case_temperature(plan):
    selected_case = plan.configs[0].scenario.scenario_instance_id
    configs = []
    reference = None
    for config in plan.configs:
        if config.scenario.scenario_instance_id != selected_case:
            configs.append(config)
            continue
        original = config.common_factors
        temperature = 0.31 if original.inference.settings.temperature != 0.31 else 0.32
        inference = original.inference.model_copy(update={
            "settings": original.inference.settings.model_copy(update={"temperature": temperature}),
        })
        effective = original.resources.settings.model_copy(update={"temperature": temperature})
        verifier = original.verifier.model_copy(update={"settings": effective})
        acceptance = original.acceptance.model_copy(update={"assessor": observed_verifier_identity(verifier)})
        common = original.model_copy(update={
            "inference": inference, "resources": original.resources.model_copy(update={"settings": effective}),
            "verifier": verifier, "acceptance": acceptance,
            "validator": FactorReference.resolved("observed-output-acceptance", observed_policy_version(acceptance)),
        })
        document = config.model_dump()
        document.update(common_factors=common, reference_b3=reference if config.configuration == "B4" else None)
        changed = freeze_observed_config(document)
        if config.configuration == "B3":
            reference = changed
        configs.append(changed)
    return ObservedNativePlan.model_validate(plan.model_copy(update={"configs": tuple(configs)}))


def test_refrozen_case_settings_drift_is_rejected_even_when_all_four_and_both_dt_arms_match():
    plans = tuple(_change_one_case_temperature(plan) for plan in observed_plan_pair())
    with pytest.raises(ValueError, match="fixed inference/transport/verifier/tool resources"):
        validate_observed_plans(ROOT, plans)


def test_same_condition_b3_reference_cannot_be_replaced_by_the_other_arm():
    on, off = observed_plan_pair()
    selected = next(config for config in on.configs if config.configuration == "B4")
    other = next(config for config in off.configs if config.configuration == "B3")
    document = selected.model_dump()
    document["reference_b3"] = other
    with pytest.raises(ValueError, match="same-condition B3"):
        freeze_observed_config(document)
