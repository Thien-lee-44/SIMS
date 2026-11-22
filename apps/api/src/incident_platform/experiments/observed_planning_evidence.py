"""Optional B4 planning wire handles, not altered evidence provenance."""

from copy import deepcopy
from typing import cast

from pydantic import TypeAdapter

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.observed_model import ObservedStructuredOutput, parse_observed_output
from incident_platform.sop.evaluation_sources import EvidenceSourceRef

PLANNING_EVIDENCE_HANDLES_VERSION = "b4-planning-evidence-handles-r1"
PLANNING_EVIDENCE_HANDLES_SUFFIX = "-" + PLANNING_EVIDENCE_HANDLES_VERSION
PLANNING_EVIDENCE_HANDLES_FIELD = "b4_planning_evidence_handles"
_PLANNING_PREFIX = "dev30-b4-diagnostic-plan-r1-"
_ATOMIC_SUFFIX = "-b4-atomic-claims-r1"
_GUIDANCE = (
    "Use short handles from evidence_by_handle in evidence_refs of assessment claims, proposed actions "
    "and mandatory missing information. Cite only listed and relevant handles. Never copy run IDs "
    "for these references, invent a handle, reuse it twice in the same list or put handles elsewhere. "
    "Keep all State conflict and non-evidence citations in their ordinary typed form."
)
_OWNED_REFS = TypeAdapter(tuple[EvidenceSourceRef, ...])


def planning_evidence_handles_enabled(configuration: str, suite: str, role: str | None) -> bool:
    return (configuration == "B4" and role == "planning" and suite.startswith(_PLANNING_PREFIX)
            and suite.removesuffix(_ATOMIC_SUFFIX).endswith(PLANNING_EVIDENCE_HANDLES_SUFFIX))


def planning_evidence_projection(evidence: tuple[EvidenceSourceRef, ...]) -> dict[str, object]:
    return {
        "version": PLANNING_EVIDENCE_HANDLES_VERSION,
        "guidance": _GUIDANCE,
        "evidence_by_handle": {f"e{index}": ref.model_dump(mode="json")
                               for index, ref in enumerate(evidence, start=1)},
    }


def _request_projection(request: InferenceRequest) -> dict[str, object] | None:
    if request.context.role != "planning" or len(request.messages) != 2:
        return None
    message = request.messages[1]
    if message.role != "user" or f'"{PLANNING_EVIDENCE_HANDLES_FIELD}"' not in message.content:
        return None
    material = strict_json_loads(message.content)
    if not isinstance(material, dict) or PLANNING_EVIDENCE_HANDLES_FIELD not in material:
        return None  # Quoted marker in evidence, never an application projection.
    return cast(dict[str, object], material)


def planning_request_uses_handles(request: InferenceRequest) -> bool:
    return _request_projection(request) is not None


def _bound_handles(
    request: InferenceRequest, material: dict[str, object],
    owned_evidence: tuple[EvidenceSourceRef, ...] | None,
) -> dict[str, object]:
    records = material.get("canonical_evidence_records")
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("planning handles require captured canonical evidence records")
    refs = _OWNED_REFS.validate_python(tuple({
        "schema_id": row.get("schema_id"), "schema_version": row.get("schema_version"),
        "run_id": request.context.run_id, "evidence_id": row.get("evidence_id"),
    } for row in records))
    if len(set(refs)) != len(refs) or (owned_evidence is not None and refs != owned_evidence):
        raise ValueError("captured planning handles differ from the exact delivered evidence")
    expected = planning_evidence_projection(refs)
    if material.get(PLANNING_EVIDENCE_HANDLES_FIELD) != expected:
        raise ValueError("captured planning evidence handle table differs from its original records")
    return cast(dict[str, object], expected["evidence_by_handle"])


def parse_owned_planning_candidate(
    value: object, *, request: InferenceRequest | None = None,
    owned_evidence: tuple[EvidenceSourceRef, ...] | None = None,
) -> ObservedStructuredOutput:
    material = _request_projection(request) if request is not None else None
    if request is None:
        return parse_observed_output(value)
    if material is None:
        from incident_platform.output.observed_planning_wire import parse_observed_planning_wire

        return parse_observed_planning_wire(value, request) if isinstance(value, (str, dict)) else parse_observed_output(value)
    bound = _bound_handles(request, material, owned_evidence)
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
                    if citation not in bound:
                        raise ValueError("unknown or undelivered planning evidence handle")
                    citation = deepcopy(bound[citation])
                resolved.append(citation)
            item["evidence_refs"] = resolved
    return parse_observed_output(document)
