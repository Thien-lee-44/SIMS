"""Optional response review leaves out model inputs and raw provider replies."""

import json
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from incident_platform.contracts.baselines import B1, B2, B4
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNSUPPORTED
from incident_platform.evaluation import compare_responses
from incident_platform.evaluation.response_review import open_response_review, write_response_review
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.storage.archive import ObservedNativeAttempt
from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.sop.evaluation_sources import EvidenceSourceRef


def test_private_review_keeps_outputs_separate_and_leaves_out_prompts(tmp_path: Path) -> None:
    accepted = Mock()
    accepted.model_dump.return_value = {"assessment": {"summary": "accepted structured"}}
    rejected = Mock()
    rejected.model_dump.return_value = {"assessment": {"summary": "unaccepted structured"}}
    ref = EvidenceSourceRef(
        schema_id=EvidenceKind.RECORD, run_id="run-2", evidence_id="ev-1",
    )
    rejected.assessment.claims = (
        SimpleNamespace(claim_id="claim-1", statement="Supported observation", evidence_refs=(ref,)),
        SimpleNamespace(claim_id="claim-2", statement="Unsupported observation", evidence_refs=(ref,)),
    )
    basis = SimpleNamespace(kind="raw_evidence")
    record = SimpleNamespace(
        dt_condition=DIGITAL_TWIN_ON, configuration=B1, scenario_instance_id="sample_room_report", scenario_input_id="sample_reports",
        repetition_index=1, run_id="run-1", execution_status=RUN_COMPLETED, final_outcome="human_handoff",
        incident_id="incident", final_basis=basis,
    )
    attempt = SimpleNamespace(
        record=record,
        acceptance=SimpleNamespace(candidate=rejected, result=SimpleNamespace(output=accepted, outcome="other")),
        calls=("raw-provider-envelope-decoy",), inputs={"prompt": b"raw-prompt-decoy"},
    )
    with open_response_review(tmp_path) as review:
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
        record.dt_condition, record.run_id = DIGITAL_TWIN_OFF, "run-2"
        attempt.acceptance.result = SimpleNamespace(
            outcome="human_handoff", output=None, violations=(), verification=SimpleNamespace(
                violations=(), claim_checks=(
                    SimpleNamespace(claim_id="claim-1", status=CLAIM_SUPPORTED, evidence_refs=(ref,)),
                    SimpleNamespace(claim_id="claim-2", status=CLAIM_UNSUPPORTED, evidence_refs=(ref,)),
                ),
            ),
        )
        attempt.acceptance.context = SimpleNamespace(
            evidence_sources=(ref,), run_id="run-2", incident_id="incident", basis=basis,
            sop_evaluations=(), source_receipt_ids=(),
        )
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
        record.configuration, record.run_id = B2, "run-3"
        record.execution_status, record.final_outcome = "failed", None
        attempt.acceptance = None
        write_response_review(review, cast(ObservedNativeAttempt, attempt))
    output = tmp_path / "saved_replies/cases.ndjson"
    assert stat.S_IMODE(output.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    original = output.read_text()
    assert "decoy" not in original
    a, b, c = [json.loads(line) for line in original.splitlines()]
    assert a["schema_id"] == "model_response_review"
    assert "schema_version" not in a
    assert "recorded_source_observations" in a
    assert a["accepted_output"] == accepted.model_dump.return_value
    assert a["unaccepted_structured_candidate"] is None
    assert b["accepted_output"] is None
    assert b["unaccepted_structured_candidate"] == rejected.model_dump.return_value
    assert a["grounded_handoff_summary"] is None
    assert a["grounded_handoff_unavailable_reason"] == "no_independently_saved_handoff_summary"
    assert b["grounded_handoff_summary"]["source"] == "application_fallback"
    assert b["grounded_handoff_summary"]["findings"] == [{
        "statement": "Supported observation", "evidence_refs": [ref.model_dump(mode="json")],
    }]
    assert b["grounded_handoff_unavailable_reason"] is None
    assert c["structured_output_unavailable_reason"] == "no_saved_structured_candidate"
    with pytest.raises(FileExistsError):
        open_response_review(tmp_path)
    assert output.read_text() == original


def test_compare_responses_closes_input_when_duplicate_row_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "responses.ndjson"
    row = json.dumps({
        "schema_id": "model_response_review",
        "baseline": B4,
        "case_id": "sample",
        "repetition": 1,
        "scenario_input_id": "sample",
        "condition": "on",
    })
    path.write_text(f"{row}\n{row}\n", encoding="utf-8")
    stream = path.open(encoding="utf-8")
    monkeypatch.setattr(Path, "open", Mock(return_value=stream))
    with pytest.raises(ValueError, match="duplicate result identity") as rejected:
        compare_responses.main([str(path)])
    assert rejected.value.__traceback__ is not None
    assert stream.closed
    assert not path.with_name("side-by-side.html").exists()
