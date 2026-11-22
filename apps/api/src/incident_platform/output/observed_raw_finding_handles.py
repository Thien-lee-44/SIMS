"""Wire-only B1 raw finding handles; strict canonical validation still owns admission."""

from hashlib import sha256

import rfc8785

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.observed_model import ObservedStructuredOutput, parse_observed_output

RAW_FINDING_HANDLES_MARKER = "rf1"
RAW_FINDING_HANDLES_MATERIAL = "b1_owned_raw_finding_handles_r1"


def raw_finding_handle(call_id: str, index: int, row: dict) -> str:
    return "rawf-" + sha256(rfc8785.dumps([call_id, index, row])).hexdigest()[:16]


def decode_raw_findings(document: dict, call_id: str, projection: object) -> dict:
    if not isinstance(projection, dict):
        raise ValueError("invalid owned raw finding wire inventory")
    order, inventory = projection.get("required"), projection.get("inventory")
    if (not isinstance(order, list) or not isinstance(inventory, dict)
            or any(not isinstance(handle, str) for handle in order)
            or len(set(order)) != len(order) or set(order) != set(inventory)):
        raise ValueError("invalid owned raw finding wire inventory")
    if any(not isinstance(inventory[handle], dict)
           or raw_finding_handle(call_id, i, inventory[handle]) != handle
           for i, handle in enumerate(order)):
        raise ValueError("raw finding inventory differs from original planning request")
    if document.get("source_findings") != order:
        raise ValueError("raw finding handles must exactly match supplied order and coverage")
    return document | {"source_findings": [inventory[handle] for handle in order]}


def parse_raw_planning_output(text: str, request: InferenceRequest) -> ObservedStructuredOutput:
    if request.context.role is not None or request.context.state_version is not None or len(request.messages) != 2:
        return parse_observed_output(text)
    raw = request.messages[1].content
    if RAW_FINDING_HANDLES_MATERIAL not in raw:
        return parse_observed_output(text)
    material = strict_json_loads(raw)
    if not isinstance(material, dict) or RAW_FINDING_HANDLES_MATERIAL not in material:
        return parse_observed_output(text)
    document = strict_json_loads(text)
    if not isinstance(document, dict):
        return parse_observed_output(document)
    return parse_observed_output(decode_raw_findings(document, request.call_id, material[RAW_FINDING_HANDLES_MATERIAL]))
