"""Save model replies and source checks for private review."""

import json
import os
from pathlib import Path
from typing import TextIO

from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.baselines import B4
from incident_platform.evaluation.review_claim_checks import private_claim_review
from incident_platform.experiments.runs.handoff_summary import (
    render_handoff_for_review,
    render_human_handoff,
)
from incident_platform.experiments.storage.archive import ObservedNativeAttempt

RESPONSE_REVIEW_SCHEMA = "model_response_review"


def open_response_review(work: Path) -> TextIO:
    directory = work / "saved_replies"
    directory.mkdir(mode=0o700)
    fd = os.open(directory / "cases.ndjson", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(fd, "w", encoding="utf-8")


def write_response_review(stream: TextIO, attempt: ObservedNativeAttempt) -> None:
    record = attempt.record
    acceptance = attempt.acceptance
    accepted = acceptance.result.output if acceptance is not None else None
    candidate = acceptance.candidate if acceptance is not None and accepted is None else None
    handoff = render_human_handoff(attempt)
    row = {
        "schema_id": RESPONSE_REVIEW_SCHEMA,
        "condition": record.dt_condition,
        "baseline": record.configuration,
        "case_id": record.scenario_instance_id,
        "scenario_input_id": record.scenario_input_id,
        "repetition": record.repetition_index,
        "run_id": record.run_id,
        "status": record.execution_status,
        "final_outcome": record.final_outcome,
        "accepted_output": accepted.model_dump(mode="json") if accepted is not None else None,
        "unaccepted_structured_candidate": candidate.model_dump(mode="json") if candidate is not None else None,
        "structured_output_unavailable_reason": (
            "no_saved_structured_candidate" if accepted is None and candidate is None else None
        ),
        "grounded_handoff_summary": handoff,
        "recorded_source_observations": render_handoff_for_review(attempt),
        "grounded_handoff_unavailable_reason": (
            None if handoff is not None else "no_independently_saved_handoff_summary"
            if record.final_outcome == HUMAN_HANDOFF else "not_a_human_handoff"
        ),
    }
    if record.configuration == B4 and acceptance is not None:
        row["semantic_verifier"] = private_claim_review(
            acceptance.candidate, acceptance.result.verification,
        )
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())
