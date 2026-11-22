from incident_platform.experiments.observed_planning_summary import b4_summary_facts_projection


def test_advisory_v2_keeps_owner_findings_exact_without_fact_or_authority_promotion() -> None:
    prefix = "dev30-b4-diagnostic-plan-r1-test"
    old = b4_summary_facts_projection("B4", prefix + "-sumfact1", "planning")
    new = b4_summary_facts_projection("B4", prefix + "-sumfact2", "planning")
    assert old is not None and old["version"] == "b4-summary-facts-only-r1"
    assert "or SOP actually marks it unknown" in old["guidance"]
    assert new is not None and new["version"] == "b4-summary-facts-only-r2"
    guidance = new["guidance"]
    assert "Keep every delivered unresolved SOP item exactly in source_findings" in guidance
    assert "using only a SOP step citation" in guidance
    assert "no policy condition requires human judgment" in guidance
    assert "operator_decision_requested to null and leave proposed_actions empty" in guidance
    assert "Keep human_handoff when a human judgment is required" in guidance
    assert "Neither outcome establishes authority or permits operational action" in guidance
    assert b4_summary_facts_projection("B3", prefix + "-sumfact2", "planning") is None
    assert b4_summary_facts_projection("B4", prefix + "-sumfact2", "verification") is None
