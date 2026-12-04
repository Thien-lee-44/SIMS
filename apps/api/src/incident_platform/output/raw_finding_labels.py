"""Read the short source labels given to the B1 planning model."""

from collections.abc import Mapping

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.output_with_source_findings import (
    ObservedStructuredOutput,
    parse_observed_output,
)

RAW_FINDING_HANDLES_MARKER = "raw_findings"
RAW_FINDING_HANDLES_MATERIAL = "raw_finding_labels"


def raw_finding_handle(call_id: str, index: int, row: Mapping[str, object]) -> str:
    return "rawf-" + hash_bytes(write_stable_json([call_id, index, dict(row)]))[:16]


def decode_raw_findings(document: Mapping[str, object], call_id: str, labels: object) -> dict[str, object]:
    if not isinstance(labels, dict):
        raise ValueError("raw evidence finding labels do not match their list")
    order, inventory = labels.get("required"), labels.get("inventory")
    if (not isinstance(order, list) or not isinstance(inventory, dict)
            or any(not isinstance(handle, str) for handle in order)
            or len(set(order)) != len(order) or set(order) != set(inventory)):
        raise ValueError("raw evidence finding labels do not match their list")
    if any(not isinstance(inventory[handle], dict)
           or raw_finding_handle(call_id, i, inventory[handle]) != handle
           for i, handle in enumerate(order)):
        raise ValueError("the raw evidence finding labels differ from those sent to the model")
    if document.get("source_findings") != order:
        raise ValueError("copy every raw evidence finding label in the order supplied")
    return {**document, "source_findings": [inventory[handle] for handle in order]}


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
