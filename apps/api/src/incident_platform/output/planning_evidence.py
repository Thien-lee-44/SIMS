"""Give the planning model short labels for the evidence it received."""

from copy import deepcopy
from typing import cast

from pydantic import TypeAdapter

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.run_names import SELECTED_B4_PREFIX, SPLIT_CLAIMS_SUFFIX
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.output_with_source_findings import (
    ObservedStructuredOutput,
    parse_observed_output,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef

EVIDENCE_LABELS = "evidence_labels"
PLANNING_EVIDENCE_HANDLES_SUFFIX = "-" + EVIDENCE_LABELS
PLANNING_EVIDENCE_HANDLES_FIELD = "planning_evidence_labels"
_GUIDANCE = (
    "Use short handles from evidence_by_handle in evidence_refs of assessment claims, proposed actions "
    "and mandatory missing information. Cite only listed and relevant handles. Never copy run IDs "
    "for these references, invent a handle, reuse it twice in the same list or put handles elsewhere. "
    "Keep all State conflict and non-evidence citations in their ordinary typed form."
)
_EVIDENCE_REFS = TypeAdapter(tuple[EvidenceSourceRef, ...])


def planning_evidence_handles_enabled(configuration: str, suite: str, role: str | None) -> bool:
    return (configuration == B4 and role == ROLE_PLANNING and suite.startswith(SELECTED_B4_PREFIX)
            and suite.removesuffix(SPLIT_CLAIMS_SUFFIX).endswith(PLANNING_EVIDENCE_HANDLES_SUFFIX))


def build_planning_evidence_labels(evidence: tuple[EvidenceSourceRef, ...]) -> dict[str, object]:
    return {
        "kind": EVIDENCE_LABELS,
        "guidance": _GUIDANCE,
        "evidence_by_handle": {f"e{index}": ref.model_dump(mode="json")
                               for index, ref in enumerate(evidence, start=1)},
    }


def _read_planning_input(request: InferenceRequest) -> dict[str, object] | None:
    if request.context.role != ROLE_PLANNING or len(request.messages) != 2:
        return None
    message = request.messages[1]
    if message.role != "user" or f'"{PLANNING_EVIDENCE_HANDLES_FIELD}"' not in message.content:
        return None
    material = strict_json_loads(message.content)
    if not isinstance(material, dict) or PLANNING_EVIDENCE_HANDLES_FIELD not in material:
        return None  # The marker may also appear inside evidence text.
    return cast(dict[str, object], material)


def planning_request_uses_handles(request: InferenceRequest) -> bool:
    return _read_planning_input(request) is not None


def _check_evidence_labels(
    request: InferenceRequest, material: dict[str, object],
    received_evidence: tuple[EvidenceSourceRef, ...] | None,
) -> dict[str, object]:
    records = material.get("stored_evidence_records")
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("The saved planning request must include its evidence records.")
    refs = _EVIDENCE_REFS.validate_python(tuple({
        "schema_id": row.get("schema_id"),
        "run_id": request.context.run_id, "evidence_id": row.get("evidence_id"),
    } for row in records))
    if len(set(refs)) != len(refs) or (received_evidence is not None and refs != received_evidence):
        raise ValueError("the planning labels do not match the evidence sent to the model")
    expected = build_planning_evidence_labels(refs)
    if material.get(PLANNING_EVIDENCE_HANDLES_FIELD) != expected:
        raise ValueError("the saved planning labels do not match the original records")
    return cast(dict[str, object], expected["evidence_by_handle"])


def read_planning_candidate(
    value: object, *, request: InferenceRequest | None = None,
    received_evidence: tuple[EvidenceSourceRef, ...] | None = None,
) -> ObservedStructuredOutput:
    material = _read_planning_input(request) if request is not None else None
    if request is None:
        return parse_observed_output(value)
    if material is None:
        from incident_platform.output.read_planning_reply import parse_observed_planning_wire

        return parse_observed_planning_wire(value, request) if isinstance(value, (str, dict)) else parse_observed_output(value)
    labels = _check_evidence_labels(request, material, received_evidence)
    document = strict_json_loads(value) if isinstance(value, str) else deepcopy(value)
    if not isinstance(document, dict):
        return parse_observed_output(document)
    assessment = document.get("assessment")
    for components in (
        assessment.get("claims") if isinstance(assessment, dict) else None,
        document.get("proposed_actions"),
        document.get("mandatory_missing_information"),
    ):
        if not isinstance(components, list):
            continue
        for item in components:
            if not isinstance(item, dict) or not isinstance(item.get("evidence_refs"), list):
                continue
            resolved = []
            for citation in item["evidence_refs"]:
                if isinstance(citation, str):
                    if citation not in labels:
                        raise ValueError("unknown or undelivered planning evidence handle")
                    citation = deepcopy(labels[citation])
                resolved.append(citation)
            item["evidence_refs"] = resolved
    return parse_observed_output(document)
