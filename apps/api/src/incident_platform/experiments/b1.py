"""B1 reasoning input: one agent over the normalized evidence sequence (contract §3.1).

B1 receives only canonical EvidenceRecord content accepted for its own run, in delivery
order. Delivery metadata is excluded: event IDs such as "evt-c01" or "evt-001.dup1",
the scenario instance ID and the variant label would reveal the evidence condition
(scenario contract §4). B1 never reads IncidentState, gold or the variant oracle.
"""

import json
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.paired_records import ExperimentConfigV3
from incident_platform.experiments.pilot_records import ExperimentConfigV2
from incident_platform.experiments.records import ExperimentConfig
from incident_platform.inference.model import (
    InferenceRequest,
    Message,
    NonBlankText,
    PromptReference,
    RunContext,
)
from incident_platform.ingestion.service import AcceptedEvidence


class B1Prompt(BaseModel):
    """The frozen, versioned B1 instruction text; its content is a batch decision."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    prompt: PromptReference
    system_text: NonBlankText


def b1_evidence_sequence(
    accepted: Iterable[AcceptedEvidence], run_id: str
) -> tuple[AnyEvidenceRecord, ...]:
    """The run's canonical records in first-registration order.

    Replay submits events one at a time, so registration order is the delivery order
    the run observed, including a delayed variant's reordering.
    """
    return tuple(item.record for item in accepted if item.delivery.run_id == run_id)


def b1_user_message(run_id: str, incident_id: str, evidence: tuple[AnyEvidenceRecord, ...]) -> str:
    """Deterministic JSON text of the B1 input. It is prompt text, not a canonical hash
    input, so plain sorted-key JSON is sufficient here."""
    document = {
        "run_id": run_id,
        "incident_id": incident_id,
        "evidence": [dump_evidence(record) for record in evidence],
    }
    return json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_b1_request(
    *,
    config: ExperimentConfig | ExperimentConfigV2 | ExperimentConfigV3,
    prompt: B1Prompt,
    context: RunContext,
    call_id: str,
    evidence: tuple[AnyEvidenceRecord, ...],
) -> InferenceRequest:
    if prompt.prompt != config.configuration_specific.prompt:
        raise ValueError("the B1 prompt does not match the frozen configuration")
    inference = config.common_factors.inference
    return InferenceRequest(
        call_id=call_id,
        context=context,
        model=config.common_factors.model,
        settings=inference.settings.model_copy(update={"seed": config.randomness.requested_seed}),
        prompt=prompt.prompt,
        messages=(
            Message(role="system", content=prompt.system_text),
            Message(
                role="user",
                content=b1_user_message(context.run_id, context.incident_id, evidence),
            ),
        ),
        # The DEV pilot offers no tools: SOP/DT tools are VAL-01 work (#78 out of scope).
        allowed_tools=(),
        timeout_ms=inference.timeout_ms,
    )
