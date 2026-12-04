"""Check how B4 describes facts for the planning role."""

import json

from workflow_plan_setup import ROOT, observed_template

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.experiments.commands import campaign
from incident_platform.experiments.inputs.build_plan import build_selected_b4_plans
from incident_platform.experiments.runs.check_reported_locations import (
    reported_location_coverage_enabled,
)
from incident_platform.experiments.runs.plan_summary import (
    CITED_SUMMARY,
    b4_report_facts,
)
from incident_platform.output.planning_evidence import planning_evidence_handles_enabled


def test_cited_summary_changes_only_the_planning_guidance() -> None:
    case_ids = frozenset({"backup-power-fault-missing-evidence"})
    source = observed_template()
    default_plan, _ = build_selected_b4_plans(ROOT, source, case_ids)
    scoped, plans = build_selected_b4_plans(ROOT, source, case_ids, atomic_claims=True,
        planning_evidence_handles=True, reported_location_coverage=True, summarize_cited_facts=True)
    assert b4_report_facts(B4, default_plan.suite_id, ROLE_PLANNING) is None
    assert scoped.suite_id != default_plan.suite_id and scoped.common_factors == default_plan.common_factors
    assert scoped.adaptive_policy == default_plan.adaptive_policy and scoped.fixed_policy == default_plan.fixed_policy
    for plan in plans:
        for config in plan.configs:
            for role in config.configuration_specific.roles:
                report_facts = b4_report_facts(config.configuration, config.suite_id, role.role_id)
                if config.configuration != B4 or role.role_id != ROLE_PLANNING:
                    assert report_facts is None
                    continue
                assert report_facts is not None and report_facts["kind"] == CITED_SUMMARY
                assert planning_evidence_handles_enabled(config.configuration, config.suite_id, role.role_id)
                assert reported_location_coverage_enabled(config.configuration, config.suite_id, role.role_id)
                guidance = report_facts["guidance"]
                assert "use only the facts that already have citations in assessment.claims" in guidance
                assert "exclusively in the appropriate final fields" in guidance
                assert "If delivered mandatory SOP findings leave impact unknown" in guidance
                assert "Do not infer that any particular function is affected" in guidance

def test_cited_summary_flag_needs_selected_b4_cases(capsys) -> None:
    flag = "--b4-summarize-cited-facts"
    arguments = campaign.parser().parse_args(["run", flag, "--baseline", B4])
    assert arguments.b4_summarize_cited_facts

    assert campaign.main(["run", flag]) != 0
    report = json.loads(capsys.readouterr().out)
    assert report["code"] == "B4_TEST_SETTINGS_REQUIRE_SELECTED_CASES"
    assert "--case-id" in report["fix"]
