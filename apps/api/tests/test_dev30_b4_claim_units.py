from types import SimpleNamespace

from incident_platform.experiments.b4_deferred_sop import enabled as deferred_enabled

from incident_platform.experiments.dev30_reported_location_coverage import (
    REPORTED_LOCATION_COVERAGE_SUFFIX, reported_location_coverage_enabled,
)
from incident_platform.experiments.observed_b4_claim_units import b4_claim_units_projection
from incident_platform.experiments.observed_planning_evidence import (
    PLANNING_EVIDENCE_HANDLES_SUFFIX, planning_evidence_handles_enabled,
)
from incident_platform.experiments.observed_planning_summary import b4_summary_facts_projection
from incident_platform.experiments.observed_requests import _b4_atomic_claims_projection
from incident_platform.experiments.observed_role_basis_echo import _ECHO_SUITE


def test_panel_specific_claim_units_leave_r18_opt_ins_active_and_scoped():
    prefix = "dev30-b4-diagnostic-plan-r1-"
    base = prefix + 21 * "a" + "-c1"
    tail = "-be-sumfact1" + REPORTED_LOCATION_COVERAGE_SUFFIX + PLANNING_EVIDENCE_HANDLES_SUFFIX + "-b4-atomic-claims-r1"
    suite = base + tail
    assert len(suite + "-off") <= 128
    combined = prefix + 18 * "a" + "-ds-c1" + tail
    assert b4_claim_units_projection("B4", combined, "planning")
    assert deferred_enabled(combined)
    projected = b4_claim_units_projection("B4", suite, "planning")
    assert projected is not None
    assert "single edge" in projected["topology_location"]
    assert "Do not combine" in projected["reported_location"]
    assert "Never combine multiple SOP requirement occurrences" in projected["unresolved_sop"]
    assert "Keep all exact source_findings" in projected["unresolved_sop"]
    assert _ECHO_SUITE.match(suite)
    assert _ECHO_SUITE.match(prefix + 18 * "a" + "-ds-c1" + tail)
    assert _b4_atomic_claims_projection(SimpleNamespace(configuration="B4", suite_id=suite),
                                        SimpleNamespace(role_id="planning"))
    assert b4_summary_facts_projection("B4", suite, "planning")
    assert reported_location_coverage_enabled("B4", suite, "planning")
    assert planning_evidence_handles_enabled("B4", suite, "planning")
    assert b4_claim_units_projection("B3", suite, "planning") is None
    assert b4_claim_units_projection("B4", suite, "sop_context_retrieval") is None
    assert b4_claim_units_projection("B4", suite.replace("-c1", ""), "planning") is None
