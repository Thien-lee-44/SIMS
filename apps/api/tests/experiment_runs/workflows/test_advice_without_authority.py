from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.contracts.baselines import B3, B4
from incident_platform.contracts.run_names import SELECTED_B4_PREFIX
from incident_platform.experiments.runs.plan_summary import (
    B4_SUMMARY_FACTS_SUFFIX,
    CITED_SUMMARY,
    b4_report_facts,
)


def test_advice_keeps_checked_findings_without_approving_actions() -> None:
    suite = SELECTED_B4_PREFIX + B4_SUMMARY_FACTS_SUFFIX
    advice = b4_report_facts(B4, suite, ROLE_PLANNING)
    assert advice is not None and advice["kind"] == CITED_SUMMARY
    guidance = advice["guidance"]
    assert "Keep every delivered unresolved SOP item exactly in source_findings" in guidance
    assert "using only a SOP step citation" in guidance
    assert "no policy condition requires human claim check" in guidance
    assert "operator_decision_requested to null and leave proposed_actions empty" in guidance
    assert "Keep human_handoff when a human claim check is required" in guidance
    assert "Neither outcome establishes authority or permits operational action" in guidance
    assert b4_report_facts(B3, suite, ROLE_PLANNING) is None
    assert b4_report_facts(B4, suite, ROLE_VERIFICATION) is None
