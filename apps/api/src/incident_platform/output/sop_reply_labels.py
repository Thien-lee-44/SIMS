"""Read short SOP step labels using the planning request that supplied them."""

from collections.abc import Mapping

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.output_with_source_findings import (
    ObservedStructuredOutput,
    parse_observed_output,
)

B3_SOP_HANDLES_SUFFIX = "-sop-step-labels"
SOP_HANDLES_MATERIAL = "sop_step_labels"
FINDING_HANDLES_MARKER = "source_findings"
FINDING_HANDLES_MATERIAL = "source_finding_labels"


def source_finding_handle(call_id: str, index: int, finding: Mapping[str, object]) -> str:
    return "find-" + hash_bytes(write_stable_json([call_id, index, dict(finding)]))[:16]


def decode_source_finding_handles(document: Mapping[str, object], call_id: str, labels: object) -> dict[str, object]:
    """Check the full label list and its order before restoring the source findings."""
    if not isinstance(labels, dict):
        raise ValueError("the source finding labels must be an object")
    order, inventory = labels.get("required"), labels.get("inventory")
    if (not isinstance(order, list) or not isinstance(inventory, dict)
            or any(not isinstance(handle, str) for handle in order)
            or len(set(order)) != len(order) or set(order) != set(inventory)):
        raise ValueError("the source finding labels do not match their list")
    if any(not isinstance(inventory[handle], dict)
           or source_finding_handle(call_id, index, inventory[handle]) != handle
           for index, handle in enumerate(order)):
        raise ValueError("the source finding labels differ from those sent to the model")
    if document.get("source_findings") != order:
        raise ValueError("source finding handles must exactly match the supplied ordered list")
    return {**document, "source_findings": [inventory[handle] for handle in order]}


def sop_step_handle(call_id: str, citation: Mapping[str, object]) -> str:
    return "sop-" + hash_bytes(write_stable_json([call_id, dict(citation)]))[:16]


def decode_sop_step_handles(document: Mapping[str, object], call_id: str, inventory: Mapping[str, object]) -> dict[str, object]:
    """Replace known labels with the SOP references sent to the model."""
    if any(not isinstance(citation, dict) or sop_step_handle(call_id, citation) != handle
           for handle, citation in inventory.items()):
        raise ValueError("the SOP step labels differ from those sent to the model")
    result = dict(document)

    def components(items: object) -> list[object]:
        if not isinstance(items, list):
            raise ValueError("entries with SOP step labels must be in an array")
        rows: list[object] = []
        for item in items:
            if not isinstance(item, dict):
                rows.append(item)
                continue
            refs = item.get("sop_refs")
            if not isinstance(refs, list):
                rows.append(item)
                continue
            if any(not isinstance(ref, str) or ref not in inventory for ref in refs):
                raise ValueError("SOP citation uses an unknown step label")
            rows.append(item | {"sop_refs": [inventory[ref] for ref in refs]})
        return rows

    assessment = result.get("assessment")
    if isinstance(assessment, dict) and "claims" in assessment:
        result["assessment"] = assessment | {"claims": components(assessment["claims"])}
    if "proposed_actions" in result:
        result["proposed_actions"] = components(result["proposed_actions"])
    return result


def parse_run_plan_reply(text: str | dict[str, object], request: InferenceRequest) -> ObservedStructuredOutput:
    if request.context.role != ROLE_PLANNING or len(request.messages) != 2:
        return parse_observed_output(text)
    raw = request.messages[1].content
    if SOP_HANDLES_MATERIAL not in raw:
        return parse_observed_output(text)
    material = strict_json_loads(raw)
    if not isinstance(material, dict) or SOP_HANDLES_MATERIAL not in material:
        return parse_observed_output(text)
    inventory = material[SOP_HANDLES_MATERIAL]
    if not isinstance(inventory, dict):
        raise ValueError("the SOP step labels must be an object")
    document = strict_json_loads(text) if isinstance(text, str) else text
    if not isinstance(document, dict):
        return parse_observed_output(document)
    if FINDING_HANDLES_MATERIAL in material:
        document = decode_source_finding_handles(document, request.call_id, material[FINDING_HANDLES_MATERIAL])
    return parse_observed_output(decode_sop_step_handles(document, request.call_id, inventory))
