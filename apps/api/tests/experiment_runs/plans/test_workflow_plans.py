"""Full planned matrix and immutable comparison controls; no calls or outcome claims."""

import json
from collections import Counter

import pytest
from pydantic import ValidationError
from workflow_plan_setup import ROOT, observed_plan_pair, observed_template

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.experiments.inputs.build_plan import (
    ObservedRepetition,
    build_observed_plans,
    read_observed_plans,
    validate_observed_plans,
    write_observed_plans,
)
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import (
    ObservedNativePlan,
    add_run_settings_hashes,
)
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.output.check_source_claims import observed_verifier_identity
from incident_platform.output.source_output_settings import observed_policy_version


def test_actual_plan_builder_covers_all_cases_baselines_conditions_and_keeps_sop():
    plans = observed_plan_pair()
    assert tuple(plan.configs[0].dt_condition for plan in plans) == (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)
    assert all(len(plan.configs) == 120 for plan in plans)
    for plan in plans:
        counts = Counter(config.configuration for config in plan.configs)
        assert counts == {B1: 30, B2: 30, B3: 30, B4: 30}
        assert len({config.scenario.scenario_instance_id for config in plan.configs}) == 30
        for config in plan.configs:
            assert config.common_factors.resources.source_profile.sop
            assert bool(config.common_factors.resources.source_profile.digital_twin) == (config.dt_condition == DIGITAL_TWIN_ON)
            assert "reference_b3" not in config.model_dump()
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
    plan_file = destination / f"dt-{DIGITAL_TWIN_ON}" / "plan.json"
    saved = json.loads(plan_file.read_bytes())
    assert saved["schema_id"] == "comparison_plan"
    assert "schema_version" not in saved and "schema_version" not in saved["configs"][0]
    plan_file.write_text(json.dumps(saved | {"schema_version": "unexpected_format"}))
    with pytest.raises(ValidationError, match="schema_version"):
        read_observed_plans(destination)


def _change_one_case_temperature(plan):
    selected_case = plan.configs[0].scenario.scenario_instance_id
    configs = []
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
        document.update(common_factors=common)
        changed = add_run_settings_hashes(document)
        configs.append(changed)
    return ObservedNativePlan.model_validate(plan.model_copy(update={"configs": tuple(configs)}))


def test_run_plan_rejects_changed_settings_even_when_all_modes_match():
    plans = tuple(_change_one_case_temperature(plan) for plan in observed_plan_pair())
    with pytest.raises(ValueError, match="fixed inference/transport/verifier/tool resources"):
        validate_observed_plans(ROOT, plans)
