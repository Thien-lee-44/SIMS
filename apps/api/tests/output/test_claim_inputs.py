from types import SimpleNamespace

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.contracts.baselines import B3, B4
from incident_platform.contracts.run_names import SELECTED_B4_PREFIX, b4_suite_suffix
from incident_platform.experiments.runs.b4_claim_parts import b4_claim_instructions
from incident_platform.experiments.runs.b4_wait_for_context import enabled as deferred_enabled
from incident_platform.experiments.runs.check_reported_locations import (
    REPORTED_LOCATION_COVERAGE_SUFFIX,
    reported_location_coverage_enabled,
)
from incident_platform.experiments.runs.check_role_state_reply import _ECHO_SUITE
from incident_platform.experiments.runs.model_requests import _b4_claim_instructions
from incident_platform.experiments.runs.plan_summary import b4_report_facts
from incident_platform.output.planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_SUFFIX,
    planning_evidence_handles_enabled,
)


def test_panel_planning_keeps_source_checks_and_limits_claims_to_role():
    base = SELECTED_B4_PREFIX + 21 * "a" + "-c1"
    tail = "-be-cited_summary" + REPORTED_LOCATION_COVERAGE_SUFFIX + PLANNING_EVIDENCE_HANDLES_SUFFIX + "-split_claims"
    suite = base + tail
    assert len(suite + "-off") <= 128
    combined = SELECTED_B4_PREFIX + 18 * "a" + "-ds-c1" + tail
    assert b4_claim_instructions(B4, combined, "planning")
    assert deferred_enabled(combined)
    projected = b4_claim_instructions(B4, suite, "planning")
    assert projected is not None
    assert "single edge" in projected["topology_location"]
    assert "Do not combine" in projected["reported_location"]
    assert "Never combine multiple SOP requirement occurrences" in projected["unresolved_sop"]
    assert "Keep all exact source_findings" in projected["unresolved_sop"]
    assert _ECHO_SUITE.match(b4_suite_suffix(suite))
    assert _ECHO_SUITE.match(b4_suite_suffix(combined))
    assert _b4_claim_instructions(SimpleNamespace(configuration=B4, suite_id=suite),
                                        SimpleNamespace(role_id=ROLE_PLANNING))
    assert b4_report_facts(B4, suite, ROLE_PLANNING)
    assert reported_location_coverage_enabled(B4, suite, ROLE_PLANNING)
    assert planning_evidence_handles_enabled(B4, suite, ROLE_PLANNING)
    assert b4_claim_instructions(B3, suite, "planning") is None
    assert b4_claim_instructions(B4, suite, ROLE_SOP_CONTEXT_RETRIEVAL) is None
    assert b4_claim_instructions(B4, suite.replace("-c1", ""), "planning") is None
