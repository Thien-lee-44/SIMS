"""Versioned B3 wire handles only; canonical output4 and admission remain unchanged."""

from hashlib import sha256

import rfc8785

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.observed_model import ObservedStructuredOutput, parse_observed_output

B3_SOP_HANDLES_SUFFIX = "-b3-sop-handles-r1"
SOP_HANDLES_MATERIAL = "b3_owned_sop_step_handles_r1"
FINDING_HANDLES_MARKER = "f1"
FINDING_HANDLES_MATERIAL = "b3_owned_source_finding_handles_r1"


def source_finding_handle(call_id: str, index: int, finding: dict) -> str:
    return "find-" + sha256(rfc8785.dumps([call_id, index, finding])).hexdigest()[:16]


def decode_source_finding_handles(document: dict, call_id: str, projection: object) -> dict:
    """Require explicit exact order/coverage before recovering each canonical row."""
    if not isinstance(projection, dict):
        raise ValueError("invalid owned source finding projection")
    order, inventory = projection.get("required"), projection.get("inventory")
    if (not isinstance(order, list) or not isinstance(inventory, dict)
            or any(not isinstance(handle, str) for handle in order)
            or len(set(order)) != len(order) or set(order) != set(inventory)):
        raise ValueError("invalid owned source finding inventory")
    if any(not isinstance(inventory[handle], dict)
           or source_finding_handle(call_id, index, inventory[handle]) != handle
           for index, handle in enumerate(order)):
        raise ValueError("owned source finding inventory differs from original call")
    if document.get("source_findings") != order:
        raise ValueError("source finding handles must exactly match the supplied ordered list")
    return document | {"source_findings": [inventory[handle] for handle in order]}


def sop_step_handle(call_id: str, citation: dict) -> str:
    return "sop-" + sha256(rfc8785.dumps([call_id, citation])).hexdigest()[:16]


def decode_sop_step_handles(document: dict, call_id: str, inventory: dict) -> dict:
    """Resolve aliases only, never repair or substitute an invalid full reference."""
    if any(not isinstance(citation, dict) or sop_step_handle(call_id, citation) != handle
           for handle, citation in inventory.items()):
        raise ValueError("B3 SOP step handle inventory does not match original call")
    result = dict(document)

    def components(items: list) -> list:
        if not isinstance(items, list):
            raise ValueError("B3 SOP handles require an exact component array")
        rows = []
        for item in items:
            if not isinstance(item, dict):
                rows.append(item)
                continue
            refs = item.get("sop_refs")
            if not isinstance(refs, list):
                rows.append(item)
                continue
            if any(not isinstance(ref, str) or ref not in inventory for ref in refs):
                raise ValueError("unknown or non-handle B3 SOP step citation")
            rows.append(item | {"sop_refs": [inventory[ref] for ref in refs]})
        return rows

    assessment = result.get("assessment")
    if isinstance(assessment, dict) and "claims" in assessment:
        result["assessment"] = assessment | {"claims": components(assessment["claims"])}
    if "proposed_actions" in result:
        result["proposed_actions"] = components(result["proposed_actions"])
    return result


def parse_owned_planning_output(text: str | dict, request: InferenceRequest) -> ObservedStructuredOutput:
    if request.context.role != "planning" or len(request.messages) != 2:
        return parse_observed_output(text)
    raw = request.messages[1].content
    if SOP_HANDLES_MATERIAL not in raw:
        return parse_observed_output(text)
    material = strict_json_loads(raw)
    if not isinstance(material, dict) or SOP_HANDLES_MATERIAL not in material:
        return parse_observed_output(text)
    inventory = material[SOP_HANDLES_MATERIAL]
    if not isinstance(inventory, dict):
        raise ValueError("invalid owned B3 SOP step handle inventory")
    document = strict_json_loads(text) if isinstance(text, str) else text
    if not isinstance(document, dict):
        return parse_observed_output(document)
    if FINDING_HANDLES_MATERIAL in material:
        document = decode_source_finding_handles(document, request.call_id, material[FINDING_HANDLES_MATERIAL])
    return parse_observed_output(decode_sop_step_handles(document, request.call_id, inventory))
