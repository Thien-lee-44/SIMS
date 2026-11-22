"""Freeze only the two real B4 cells and their B3 metadata; never an official matrix."""

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments import observed_native_plan as planner


def test_standalone_b4_plan_is_narrow_paired_and_not_accepted_as_official(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_id = "fire-corridor-smoke-01.clean"
    counted = []
    original = planner.bind_dev30_sources

    def bind(root, selected, condition):
        counted.append((selected, condition))
        return original(root, selected, condition)

    monkeypatch.setattr(planner, "bind_dev30_sources", bind)
    base = observed_template()
    with pytest.raises(ValueError, match="exact case IDs"):
        planner.build_b4_diagnostic_plans(ROOT, base, frozenset({"missing-case"}))
    scoped, plans = planner.build_b4_diagnostic_plans(ROOT, base, frozenset({case_id}))
    assert scoped.suite_id != base.suite_id
    assert counted == [(case_id, "on"), (case_id, "off")] * 2
    for condition, plan in zip(("on", "off"), plans, strict=True):
        b3, b4 = plan.configs
        assert (b3.configuration, b4.configuration) == ("B3", "B4")
        assert b4.reference_b3 == b3
        assert b4.scenario.scenario_instance_id == case_id and b4.dt_condition == condition
    with pytest.raises(ValueError, match="not an official"):
        planner.validate_observed_plans(ROOT, plans)


def test_b4_atomic_claims_opt_in_freezes_different_identity_and_only_targets_planning():
    from incident_platform.experiments.observed_native_records import B4_ATOMIC_CLAIMS_SUITE_SUFFIX
    from incident_platform.experiments.observed_requests import _b4_atomic_claims_projection

    # Scope selection uses a catalog fixture, not any persisted result or label.
    exact_case = planner.load_dev30_catalog(ROOT)[0].case_id
    requested = frozenset({exact_case})
    base = observed_template()
    legacy, old_plans = planner.build_b4_diagnostic_plans(ROOT, base, requested)
    scoped, new_plans = planner.build_b4_diagnostic_plans(ROOT, base, requested, atomic_claims=True)
    assert not legacy.suite_id.endswith(B4_ATOMIC_CLAIMS_SUITE_SUFFIX)
    assert scoped.suite_id != legacy.suite_id and scoped.suite_id.endswith(B4_ATOMIC_CLAIMS_SUITE_SUFFIX)
    assert planner.load_observed_template(scoped.model_dump_json()) == scoped
    assert scoped.adaptive_policy == legacy.adaptive_policy
    assert scoped.fixed_policy == legacy.fixed_policy
    for old, new in zip(old_plans, new_plans, strict=True):
        for previous, current in zip(old.configs, new.configs, strict=True):
            assert previous.common_factors == current.common_factors
            assert previous.configuration_specific == current.configuration_specific
            assert previous.dt_condition == current.dt_condition and previous.scenario == current.scenario
            for role in current.configuration_specific.roles:
                assert _b4_atomic_claims_projection(previous, role) is None
                guidance = _b4_atomic_claims_projection(current, role)
                if current.configuration != "B4" or role.role_id != "planning":
                    assert guidance is None
                else:
                    assert guidance["version"] == "b4-atomic-claims-r1"
                    official = current.model_copy(update={"suite_id": "official" + B4_ATOMIC_CLAIMS_SUITE_SUFFIX})
                    assert _b4_atomic_claims_projection(official, role) is None
                    text = guidance["guidance"]
                    assert "one factual proposition per assessment.claims item" in text
                    assert "including a verified DT mapping that is relevant" in text
                    assert "restate only the same backed propositions" in text
                    assert "do not assert the underlying fact or its negation" in text
                    assert "terminal.operator_decision_requested" in text
                    assert "Keep the required source_findings exact" in text
                    assert "Do not add unsupported claims, infer permission" in text
                    assert exact_case not in text
