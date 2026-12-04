"""Build B1 input from accepted evidence in delivery order."""

import json
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.evidence_run_records import EvidenceRunSettings
from incident_platform.experiments.storage.paired_records import RawAndStateRunSettings
from incident_platform.inference.model import (
    InferenceRequest,
    Message,
    NonBlankText,
    PromptReference,
    RunContext,
)
from incident_platform.ingestion.service import AcceptedEvidence
from incident_platform.output.operator_response import operator_response_instructions


class B1Prompt(BaseModel):
    """B1 instructions selected in the run settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    prompt: PromptReference
    system_text: NonBlankText


def b1_evidence_sequence(
    accepted: Iterable[AcceptedEvidence], run_id: str
) -> tuple[AnyEvidenceRecord, ...]:
    """The run's accepted records in first-registration order.

    Replay submits events one at a time, so registration order is the delivery order
    the run observed, including a delayed variant's reordering.
    """
    return tuple(item.record for item in accepted if item.delivery.run_id == run_id)


def b1_user_message(run_id: str, incident_id: str, evidence: tuple[AnyEvidenceRecord, ...]) -> str:
    """Build the B1 prompt as JSON with keys in sorted order."""
    document = {
        "run_id": run_id,
        "incident_id": incident_id,
        "evidence": [dump_evidence(record) for record in evidence],
    }
    return json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_b1_request(
    *,
    config: EvidenceRunSettings | RawAndStateRunSettings,
    prompt: B1Prompt,
    context: RunContext,
    call_id: str,
    evidence: tuple[AnyEvidenceRecord, ...],
) -> InferenceRequest:
    if prompt.prompt != config.configuration_specific.prompt:
        raise ValueError("the B1 prompt does not match the saved configuration")
    inference = config.common_factors.inference
    return InferenceRequest(
        call_id=call_id,
        context=context,
        model=config.common_factors.model,
        settings=inference.settings.model_copy(update={"seed": config.randomness.requested_seed}),
        prompt=prompt.prompt,
        messages=(
            Message(role="system", content=operator_response_instructions(prompt.system_text, material=[dump_evidence(record) for record in evidence])),
            Message(
                role="user",
                content=b1_user_message(context.run_id, context.incident_id, evidence),
            ),
        ),
        allowed_tools=(),
        timeout_ms=inference.timeout_ms,
    )
