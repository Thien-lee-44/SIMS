"""Check that the B4 planner uses the selected cases and conditions."""

import pytest
from workflow_plan_setup import ROOT, observed_template

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.run_names import SPLIT_CLAIMS
from incident_platform.experiments.inputs import build_plan as planner


def test_selected_b4_plan_is_narrow_paired_and_not_accepted_as_official(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_id = "smoke-in-corridor-complete-evidence"
    counted = []
    original = planner.load_case_sources

    def bind(root, selected, condition):
        counted.append((selected, condition))
        return original(root, selected, condition)

    monkeypatch.setattr(planner, "load_case_sources", bind)
    base = observed_template()
    with pytest.raises(ValueError, match="choose case IDs from the saved case set"):
        planner.build_selected_b4_plans(ROOT, base, frozenset({"missing-case"}))
    scoped, plans = planner.build_selected_b4_plans(ROOT, base, frozenset({case_id}))
    assert scoped.suite_id != base.suite_id
    assert scoped.suite_id.startswith("b4-selected-")
    assert counted == [(case_id, "on"), (case_id, "off")] * 2
    for condition, plan in zip(("on", "off"), plans, strict=True):
        b4, = plan.configs
        assert b4.configuration == B4 and "reference_b3" not in b4.model_dump()
        assert b4.scenario.scenario_instance_id == case_id and b4.dt_condition == condition
    with pytest.raises(ValueError, match="requires the selected-case command"):
        planner.validate_observed_plans(ROOT, plans)


def test_split_claims_change_only_b4_planning_and_the_plan_id():
    from incident_platform.contracts.run_names import SPLIT_CLAIMS_SUFFIX
    from incident_platform.experiments.runs.model_requests import _b4_claim_instructions

    # Scope selection uses a sample case list, not any persisted result or label.
    exact_case = planner.load_comparison_cases(ROOT)[0].case_id
    requested = frozenset({exact_case})
    base = observed_template()
    default_plan, old_plans = planner.build_selected_b4_plans(ROOT, base, requested)
    scoped, new_plans = planner.build_selected_b4_plans(ROOT, base, requested, atomic_claims=True)
    assert not default_plan.suite_id.endswith(SPLIT_CLAIMS_SUFFIX)
    assert scoped.suite_id != default_plan.suite_id and scoped.suite_id.endswith(SPLIT_CLAIMS_SUFFIX)
    assert planner.load_observed_template(scoped.model_dump_json()) == scoped
    assert scoped.adaptive_policy == default_plan.adaptive_policy
    assert scoped.fixed_policy == default_plan.fixed_policy
    for old, new in zip(old_plans, new_plans, strict=True):
        for previous, current in zip(old.configs, new.configs, strict=True):
            assert previous.common_factors == current.common_factors
            assert previous.configuration_specific == current.configuration_specific
            assert previous.dt_condition == current.dt_condition and previous.scenario == current.scenario
            for role in current.configuration_specific.roles:
                assert _b4_claim_instructions(previous, role) is None
                guidance = _b4_claim_instructions(current, role)
                if current.configuration != B4 or role.role_id != ROLE_PLANNING:
                    assert guidance is None
                else:
                    assert guidance["kind"] == SPLIT_CLAIMS
                    official = current.model_copy(update={"suite_id": "official" + SPLIT_CLAIMS_SUFFIX})
                    assert _b4_claim_instructions(official, role) is None
                    text = guidance["guidance"]
                    assert "one factual proposition per assessment.claims item" in text
                    assert "including a verified Digital Twin link that is relevant" in text
                    assert "restate only the same backed propositions" in text
                    assert "do not assert the underlying fact or its negation" in text
                    assert "outcome.operator_decision_requested" in text
                    assert "Copy every source_findings item as given" in text
                    assert "Do not add unsupported claims, infer permission" in text
                    assert exact_case not in text
