"""Optional private review export of already retained structured outputs."""

import json
import os
from pathlib import Path
from typing import TextIO

from incident_platform.experiments.dev30_handoff import (
    render_human_handoff,
    render_owned_handoff_observations,
)
from incident_platform.experiments.dev30_verdict_review import private_claim_review
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt


def open_response_review(work: Path) -> TextIO:
    directory = work / "response-review"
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
        "schema_version": "dev30-response-review-r1",
        "condition": record.dt_condition,
        "baseline": record.configuration,
        "case_id": record.scenario_instance_id,
        "scenario_version": record.scenario_version,
        "repetition": record.repetition_index,
        "run_id": record.run_id,
        "status": record.execution_status,
        "terminal_outcome": record.terminal_outcome,
        "accepted_output": accepted.model_dump(mode="json") if accepted is not None else None,
        "unaccepted_structured_candidate": candidate.model_dump(mode="json") if candidate is not None else None,
        "structured_output_unavailable_reason": (
            "no_retained_structured_candidate" if accepted is None and candidate is None else None
        ),
        "grounded_handoff_summary": handoff,
        "owned_observation_summary": render_owned_handoff_observations(attempt),
        "grounded_handoff_unavailable_reason": (
            None if handoff is not None else "no_independently_retained_handoff_summary"
            if record.terminal_outcome == "human_handoff" else "not_a_human_handoff"
        ),
    }
    if record.configuration == "B4" and acceptance is not None:
        row["semantic_verifier"] = private_claim_review(
            acceptance.candidate, acceptance.result.verification,
        )
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())
