"""Synthetic model replies authored from source fixtures, not a runtime repair adapter."""

from copy import deepcopy
from typing import Any  # Heterogeneous existing output fixture dictionaries.


def payload_from_fixture(output: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(output)
    for key in ("run_id", "incident_id", "basis"):
        del payload[key]
    payload.update(schema_id="incident_semantic_payload", schema_version="1.0.0")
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
