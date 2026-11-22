"""B4 summary wording is a distinct optional planning projection, not a new gate."""

from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments.dev30_reported_location_coverage import reported_location_coverage_enabled
from incident_platform.experiments.observed_native_plan import build_b4_diagnostic_plans
from incident_platform.experiments.observed_planning_evidence import planning_evidence_handles_enabled
from incident_platform.experiments.observed_planning_summary import (
    B4_SUMMARY_FACTS_VERSION,
    b4_summary_facts_projection,
)


def test_summary_facts_hint_is_versioned_planning_only_and_keeps_other_factors() -> None:
    case_ids = frozenset({"equipment-ups-power-01.missing"})
    source = observed_template()
    legacy, _ = build_b4_diagnostic_plans(ROOT, source, case_ids)
    scoped, plans = build_b4_diagnostic_plans(ROOT, source, case_ids, atomic_claims=True,
        planning_evidence_handles=True, reported_location_coverage=True, summary_facts_only=True)
    assert b4_summary_facts_projection("B4", legacy.suite_id, "planning") is None
    assert scoped.suite_id != legacy.suite_id and scoped.common_factors == legacy.common_factors
    assert scoped.adaptive_policy == legacy.adaptive_policy and scoped.fixed_policy == legacy.fixed_policy
    for plan in plans:
        for config in plan.configs:
            for role in config.configuration_specific.roles:
                projection = b4_summary_facts_projection(config.configuration, config.suite_id, role.role_id)
                if config.configuration != "B4" or role.role_id != "planning":
                    assert projection is None
                    continue
                assert projection is not None and projection["version"] == B4_SUMMARY_FACTS_VERSION
                assert planning_evidence_handles_enabled(config.configuration, config.suite_id, role.role_id)
                assert reported_location_coverage_enabled(config.configuration, config.suite_id, role.role_id)
                guidance = projection["guidance"]
                assert "not a decision rationale" in guidance and "already stated with citations" in guidance
                assert "exclusively in the appropriate terminal fields" in guidance
                assert "If delivered mandatory SOP findings leave impact unknown" in guidance
                assert "Do not infer that any particular function is affected" in guidance
