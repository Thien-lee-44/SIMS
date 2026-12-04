"""Build sample model replies from expected output."""

from copy import deepcopy
from typing import Any  # Output test data holds several JSON shapes.


def make_model_reply(output: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(output)
    for key in ("run_id", "incident_id", "basis"):
        del payload[key]
    payload.update(schema_id="incident_semantic_payload")
    components = [*payload["assessment"]["claims"], *payload["proposed_actions"]]
    for value in [*components, *payload["unresolved_conflicts"], *payload["mandatory_missing_information"]]:
        value["evidence_ids"] = [r["evidence_id"] for r in value.pop("evidence_refs")]
    for value in components:
        value["sop_refs"] = [{"evaluation_id": r["evaluation"]["evaluation_id"],
                              "step_id": r["step_ref"]["step_id"]} for r in value["sop_refs"]]
        value["digital_twin_refs"] = [{"context_id": r["context"]["context_id"],
            "entity_ids": r["entity_ids"], "relation_ids": r["relation_ids"]} for r in value["digital_twin_refs"]]
    payload["raw_source_findings"] = [{"evaluation_id": r["evaluation"]["evaluation_id"],
        "step_id": r["step_id"], "requirement_id": r["finding"]["requirement_id"]} for r in payload["raw_source_findings"]]
    return payload
