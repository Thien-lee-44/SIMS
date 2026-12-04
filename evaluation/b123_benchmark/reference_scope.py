"""Keep State delta references separate from checked output citations."""
from __future__ import annotations

import copy
from typing import Any

from incident_platform.agents.roles import RoleDefinition
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.check_source_claims import is_observed_verifier_request
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from empty_array_schema import schema_for_empty_arrays

# JSON schema and native request material contain mixed nested JSON values.
Document = dict[str, Any]
EMPTY_CATALOGUE_SIZE = 0
SOURCE_STATE_OPERATIONS = frozenset({"set_sop_applicability", "set_digital_twin_context"})
SCOPE_FIELD = "registered_state_sources"
REFERENCE_FIELDS = (("sop_catalogue_empty", "sop_refs"), ("digital_twin_catalogue_empty", "digital_twin_refs"))
REFERENCE_GUIDANCE = (
    "Checked source_material citations support final assessment and action references under the existing "
    "source and SOP checks. They are separate from delta.references, which must resolve in accepted State. "
    "A delivered source read does not register that source in State or grant action authority. "
    "input.registered_state_sources states whether each accepted-State source catalogue is empty. When a catalogue "
    "is empty its corresponding delta reference list must be []. Evidence references remain available "
    "under their existing scope checks. These domain proposals cannot register SOP or Digital Twin sources."
)


def build_reference_scope(state: IncidentState, allowed_operations: tuple[str, ...]) -> Document:
    if SOURCE_STATE_OPERATIONS.intersection(allowed_operations):
        raise ValueError("Source-changing roles need their source-gated State rules")
    checked = IncidentState.model_validate(state.model_dump(mode="json"))
    return {
        "state": bind_incident_state(checked).model_dump(mode="json"),
        "sop_catalogue_empty": not checked.sop_applicability,
        "digital_twin_catalogue_empty": not checked.digital_twin_context_refs,
        "guidance": REFERENCE_GUIDANCE,
    }


def specialize_delta_references(schema: Document, scope: Document) -> Document:
    result = copy.deepcopy(schema)
    properties = result["$defs"]["DeltaReferences"]["properties"]
    for catalogue, field in REFERENCE_FIELDS:
        empty = scope[catalogue]
        if type(empty) is not bool:
            raise ValueError("Registered State source flags must be booleans")
        if empty:
            target = properties[field]
            if target.get("type") != "array" or target.get("minItems", 0) != 0:
                raise ValueError("Unexpected State delta reference array contract")
            target["minItems"] = EMPTY_CATALOGUE_SIZE
            target["maxItems"] = EMPTY_CATALOGUE_SIZE
    return result


def response_schema(request: InferenceRequest) -> Document:
    schema = schema_for_empty_arrays(request)
    if request.context.role is None or is_observed_verifier_request(request):
        return schema
    public = strict_json_loads(request.messages[-1].content)["input"]
    scope = public[SCOPE_FIELD]
    if scope["state"] != public["role_basis_template"]:
        raise ValueError("Registered State sources differ from the current role basis")
    if SOURCE_STATE_OPERATIONS.intersection(public["allowed_state_operations"]):
        raise ValueError("Only domain proposals use this State reference scope")
    return specialize_delta_references(schema, scope)


def install_reference_scope() -> None:
    import b123.runtime as runtime
    original_material = runtime._Run.material

    def material(run: runtime._Run, role: RoleDefinition | None = None) -> Document:
        result = original_material(run, role)
        if role is None:
            return result
        if run.state is None:
            raise ValueError("A State role requires accepted State")
        scope = build_reference_scope(run.state, role.allowed_operations)
        result["input"][SCOPE_FIELD] = scope
        result["role_response_schema"] = specialize_delta_references(result["role_response_schema"], scope)
        return result

    runtime._Run.material = material
    runtime.response_schema_for_request = response_schema
