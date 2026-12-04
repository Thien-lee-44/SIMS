import logging
from json import dumps

import pytest

from incident_platform.contracts.source_operations import CHECK_SOP
from incident_platform.tracing.source_counts import (
    count_reasoning_sources,
    count_verifier_sources,
    observe_source_context,
    source_context_enabled,
    source_presence,
)


def test_count_trace_shows_verified_sources_that_were_not_sent() -> None:
    sentinel = "NEVER_EMIT_RAW_EVIDENCE_URI"
    wire = dumps({"source_observations": [{"operation": CHECK_SOP, "resource_id": sentinel}],
                  "state": {"evidence_refs": [sentinel]}})
    counts = count_reasoning_sources(wire)
    assert counts["sop_evaluation"] == 1
    result = {
        "evidence_records": source_presence("indeterminate", 2, counts["evidence_records"]),
        "sop": source_presence("required", 1, counts["sop"]),
        "digital_twin": source_presence("indeterminate", 0, counts["digital_twin"]),
    }
    assert [row["status"] for row in result.values()] == [
        "verified_not_sent", "present", "absent",
    ]
    assert source_presence("not_required", 0, 0)["status"] == "not_required"
    assert source_presence("required", None, None)["status"] == "indeterminate"
    assert sentinel not in dumps(result)


def test_compact_verifier_counts_source_links_per_claim() -> None:
    payload = dumps({"claim_material": {
        "claims": [
            {"evidence_indices": [0], "sop_indices": [], "context_indices": []},
            {"evidence_indices": [0], "sop_indices": [], "context_indices": [0]},
        ],
        "evidence": [{}], "contexts": [{}], "sops": [],
    }})
    assert count_verifier_sources(payload) == {"evidence_records": 2, "sop": 0, "digital_twin": 1}


def test_verifier_counts_source_links_from_saved_claim_text() -> None:
    claims = [{"evidence": [{}], "sops": [], "contexts": [{}]}]
    payload = dumps({"claim_material_json": dumps(claims)})
    assert count_verifier_sources(payload) == {"evidence_records": 1, "sop": 0, "digital_twin": 1}
    assert count_verifier_sources("{}") == {"evidence_records": None, "sop": None, "digital_twin": None}


def test_source_counts_require_debug_and_explicit_opt_in(caplog: pytest.LogCaptureFixture) -> None:
    logger = "incident_platform.tracing.source_counts"
    with caplog.at_level(logging.INFO, logger=logger), observe_source_context():
        assert not source_context_enabled()
    with caplog.at_level(logging.DEBUG, logger=logger):
        assert not source_context_enabled()
        with observe_source_context():
            assert source_context_enabled()
        assert not source_context_enabled()
