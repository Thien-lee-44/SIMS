from json import dumps

from incident_platform.tracing.source_context_diagnostics import (
    reasoning_projected,
    source_presence,
    verifier_projected,
)


def test_count_trace_distinguishes_absent_unprojected_and_present() -> None:
    sentinel = "NEVER_EMIT_RAW_EVIDENCE_URI"
    wire = dumps({"source_observations": [{"operation": "sop_evaluate", "resource_id": sentinel}],
                  "state": {"evidence_refs": [sentinel]}})
    counts = reasoning_projected(wire)
    assert counts["sop_evaluation"] == 1
    result = {
        "evidence_records": source_presence("indeterminate", 2, counts["evidence_records"]),
        "sop": source_presence("required", 1, counts["sop"]),
        "digital_twin": source_presence("indeterminate", 0, counts["digital_twin"]),
    }
    assert [row["status"] for row in result.values()] == [
        "authenticated_not_projected", "present", "absent",
    ]
    assert source_presence("not_required", 0, 0)["status"] == "not_required"
    assert source_presence("required", None, None)["status"] == "indeterminate"
    assert sentinel not in dumps(result)


def test_verifier_counts_memberships_not_reference_lists_or_shared_table_rows() -> None:
    payload = dumps({"schema_version": "2.0.0", "claim_material": {
        "claims": [
            {"evidence_indices": [0], "sop_indices": [], "context_indices": []},
            {"evidence_indices": [0], "sop_indices": [], "context_indices": [0]},
        ],
        "evidence": [{}], "contexts": [{}], "sops": [],
    }})
    assert verifier_projected(payload) == {"evidence_records": 2, "sop": 0, "digital_twin": 1}
