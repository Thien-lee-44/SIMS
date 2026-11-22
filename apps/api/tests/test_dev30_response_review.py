"""Opt-in local response review never captures model inputs or raw envelopes."""

import json
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from incident_platform.experiments.dev30_response_review import open_response_review, write_response_review
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_private_response_review_preserves_only_separate_owned_structured_lanes(tmp_path: Path) -> None:
    accepted = Mock()
    accepted.model_dump.return_value = {"assessment": {"summary": "accepted structured"}}
    rejected = Mock()
    rejected.model_dump.return_value = {"assessment": {"summary": "unaccepted structured"}}
    ref = EvidenceSourceRef(
        schema_id="evidence_record", schema_version="1.0.0", run_id="run-2", evidence_id="ev-1",
    )
    rejected.assessment.claims = (
        SimpleNamespace(claim_id="claim-1", statement="Supported observation", evidence_refs=(ref,)),
        SimpleNamespace(claim_id="claim-2", statement="Unsupported observation", evidence_refs=(ref,)),
    )
    record = SimpleNamespace(
        dt_condition="on", configuration="B1", scenario_instance_id="case-1", scenario_version="r1",
        repetition_index=1, run_id="run-1", execution_status="completed", terminal_outcome="human_handoff",
        incident_id="incident", final_basis=None,
    )
    attempt = SimpleNamespace(
        record=record,
        acceptance=SimpleNamespace(candidate=rejected, result=SimpleNamespace(output=accepted, outcome="other")),
        calls=("raw-provider-envelope-decoy",), inputs={"prompt": b"raw-prompt-decoy"},
    )
    with open_response_review(tmp_path) as review:
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
        record.dt_condition, record.run_id = "off", "run-2"
        attempt.acceptance.result = SimpleNamespace(
            outcome="human_handoff", output=None, violations=(), verification=SimpleNamespace(
                violations=(), judgments=(
                    SimpleNamespace(claim_id="claim-1", status="supported", evidence_refs=(ref,)),
                    SimpleNamespace(claim_id="claim-2", status="unsupported", evidence_refs=(ref,)),
                ),
            ),
        )
        attempt.acceptance.context = SimpleNamespace(
            evidence_sources=(ref,), run_id="run-2", incident_id="incident", basis=None,
            sop_evaluations=(), source_receipt_ids=(),
        )
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
        record.configuration, record.run_id = "B2", "run-3"
        record.execution_status, record.terminal_outcome = "failed", None
        attempt.acceptance = None
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
    output = tmp_path / "response-review/cases.ndjson"
    assert stat.S_IMODE(output.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    original = output.read_text()
    assert "decoy" not in original
    a, b, c = [json.loads(line) for line in original.splitlines()]
    assert a["accepted_output"] == accepted.model_dump.return_value
    assert a["unaccepted_structured_candidate"] is None
    assert b["accepted_output"] is None
    assert b["unaccepted_structured_candidate"] == rejected.model_dump.return_value
    assert a["grounded_handoff_summary"] is None
    assert a["grounded_handoff_unavailable_reason"] == "no_independently_retained_handoff_summary"
    assert b["grounded_handoff_summary"]["source"] == "application_fallback"
    assert b["grounded_handoff_summary"]["findings"] == [{
        "statement": "Supported observation", "evidence_refs": [ref.model_dump(mode="json")],
    }]
    assert b["grounded_handoff_unavailable_reason"] is None
    assert c["structured_output_unavailable_reason"] == "no_retained_structured_candidate"
    with pytest.raises(FileExistsError):
        open_response_review(tmp_path)
    assert output.read_text() == original
