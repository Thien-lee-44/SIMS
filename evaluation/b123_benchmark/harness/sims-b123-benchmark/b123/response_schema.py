"""Send supported JSON schemas to the provider without weakening native checks."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, cast

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest
from incident_platform.output.check_source_claims import (
    ObservedVerifierResponse,
    is_observed_verifier_request,
)
from incident_platform.persistence.roles.source_role_records import ObservedRoleResponse
from pydantic import JsonValue

from .response_models import BenchmarkDecision, PlanningResponse

# Native JSON Schema records contain nested objects with several value types.
Schema = dict[str, Any]


def _record(value: object, label: str) -> Schema:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object")
    return cast(Schema, value)


def _resolve(value: Schema, definitions: Schema) -> Schema:
    reference = value.get("$ref")
    if reference is None:
        return value
    if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
        raise ValueError("Response schemas may only use local definition references")
    return _record(definitions[reference.removeprefix("#/$defs/")], "schema definition")


def _disjoint_union(value: Schema, definitions: Schema) -> list[Schema]:
    """A tagged native oneOf is anyOf only when its branch tags cannot overlap."""
    discriminator = _record(value.get("discriminator"), "native union discriminator")
    name = discriminator.get("propertyName")
    if not isinstance(name, str):
        raise ValueError("Native union discriminator must name a property")
    branches = value["oneOf"]
    if not isinstance(branches, list) or not branches:
        raise ValueError("Native union must contain branches")
    used: set[str] = set()
    for branch in branches:
        resolved = _resolve(_record(branch, "union branch"), definitions)
        tag = _resolve(_record(resolved["properties"][name], "union tag"), definitions)
        values = [tag["const"]] if "const" in tag else tag.get("enum")
        if not isinstance(values, list) or not values or any(not isinstance(item, str) for item in values):
            raise ValueError("Native union tags must have explicit string values")
        if used.intersection(values):
            raise ValueError("Native union tags overlap; cannot translate oneOf")
        used.update(values)
    return cast(list[Schema], branches)


def supported_schema(source: Schema) -> Schema:
    """Translate provider syntax only; native field and cross-field rules remain."""
    original = copy.deepcopy(source)
    definitions = _record(original.get("$defs", {}), "schema definitions")

    def visit(value: object) -> object:
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        node = dict(value)
        if "oneOf" in node:
            node["anyOf"] = _disjoint_union(node, definitions)
            del node["oneOf"]
        node.pop("discriminator", None)
        if "const" in node:
            node["enum"] = [node.pop("const")]
        for unsupported in ("allOf", "not", "if", "then", "else", "dependentRequired", "dependentSchemas"):
            if unsupported in node:
                raise ValueError(f"Unsupported response schema keyword: {unsupported}")
        if node.get("type") == "object":
            properties = _record(node.get("properties", {}), "object properties")
            if node.get("additionalProperties") is not False:
                raise ValueError("Native response objects must reject extra properties")
            if set(node.get("required", [])) != set(properties):
                raise ValueError("Native response properties must all be required")
        if node.get("type") == "array" and node.get("maxItems") == 0 and node.get("items") == {}:
            # An empty tuple has no element type; maxItems=0 still requires [].
            node["items"] = {"type": "string"}
        return {key: visit(item) for key, item in node.items()}

    result = cast(Schema, visit(original))
    if result.get("type") != "object" or "anyOf" in result:
        raise ValueError("The response schema root must be one object")
    return result


def _literal_record(value: Mapping[str, object]) -> Schema:
    properties: Schema = {}
    for name, item in value.items():
        if isinstance(item, Mapping):
            properties[name] = _literal_record(item)
        elif item is None:
            properties[name] = {"type": "null"}
        elif isinstance(item, bool):
            properties[name] = {"type": "boolean", "enum": [item]}
        elif isinstance(item, int):
            properties[name] = {"type": "integer", "enum": [item]}
        elif isinstance(item, str):
            properties[name] = {"type": "string", "enum": [item]}
        else:
            raise ValueError("A response identity template must contain objects or scalar values")
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _specialize(schema: Schema, public: Schema, *, role: bool, verifier: bool = False) -> Schema:
    definitions = _record(schema.get("$defs", {}), "schema definitions")
    basis = public.get("basis")
    if not isinstance(basis, dict):
        raise ValueError("Response input has no checked basis")
    if basis.get("kind") == "state":
        binding = _record(basis.get("state"), "State binding")
        if "StateBinding" in definitions:
            definitions["StateBinding"] = _literal_record(binding)
    # The final output and the source citations must use the same representation.
    representation = basis.get("kind")
    if representation not in {"state", "raw_evidence"}:
        raise ValueError("Unknown response basis representation")
    observed = definitions.get("ObservedStructuredOutput")
    if isinstance(observed, dict):
        observed["properties"]["basis"] = {
            "$ref": "#/$defs/StateOutputBasis" if representation == "state" else "#/$defs/RawEvidenceScopeBasis"
        }
        for key in ("run_id", "incident_id"):
            observed["properties"][key] = {"type": "string", "enum": [public[key]]}
    if verifier:
        schema["properties"]["basis"] = {
            "$ref": "#/$defs/StateOutputBasis" if representation == "state" else "#/$defs/RawEvidenceScopeBasis"
        }
    sop_name = "StateCaseEvaluationRef" if representation == "state" else "RawCaseEvaluationRef"
    for name in ("ObservedSopCitation", "ObservedUnresolvedFinding"):
        if name in definitions:
            definitions[name]["properties"]["evaluation"] = {"$ref": f"#/$defs/{sop_name}"}
    if "CommonDtCitation" in definitions:
        dt_name = "DtContextArtifactRef" if representation == "state" else "RawDtContextRef"
        definitions["CommonDtCitation"]["properties"]["context"] = {"$ref": f"#/$defs/{dt_name}"}
    if role:
        role_schema = definitions.get("ObservedRoleResponse", schema)
        for key in ("role_id", "role_profile"):
            role_schema["properties"][key] = {"type": "string", "enum": [public[key]]}
        role_schema["properties"]["proposals"]["maxItems"] = 4
        definitions["RoleProposal"]["properties"]["gate"] = {"$ref": "#/$defs/DomainGate"}
        allowed = set(public["allowed_state_operations"])
        change_items = definitions["StateDelta"]["properties"]["changes"]["items"]
        permitted = []
        for branch in change_items["anyOf"]:
            definition = _resolve(branch, definitions)
            if set(definition["properties"]["op"]["enum"]).issubset(allowed):
                permitted.append(branch)
        if not permitted:
            role_schema["properties"]["proposals"]["maxItems"] = 0
        else:
            change_items["anyOf"] = permitted
        template = public["delta_template"]
        delta_properties = definitions["StateDelta"]["properties"]
        for key in ("run_id", "incident_id", "created_at", "change_rule"):
            delta_properties[key] = {"type": "string", "enum": [template[key]]}
        definitions["DeltaActor"] = _literal_record(_record(template["actor"], "delta actor"))
    # Separate names prevent an action from accidentally reusing a claim's ID.
    # Native validation still checks uniqueness within and across the two arrays.
    for definition, prefix in (("ObservedClaim", "assessment"), ("ObservedAction", "action")):
        if definition in definitions:
            definitions[definition]["properties"]["claim_id"] = {
                "type": "string", "pattern": f"^{prefix}-[1-9][0-9]*$"
            }
    return schema


def response_schema_for_request(request: InferenceRequest) -> dict[str, JsonValue]:
    """Choose the schema from the installed request role, never from a model reply."""
    if not request.messages or request.messages[-1].role != "user":
        raise ValueError("The checked request must end with its application input")
    material = _record(strict_json_loads(request.messages[-1].content), "request material")
    if is_observed_verifier_request(request):
        basis = _record(material.get("response_basis"), "verifier response basis")
        public = {"basis": basis}
        schema = _specialize(supported_schema(ObservedVerifierResponse.model_json_schema()),
                             public, role=False, verifier=True)
    else:
        public = _record(material.get("input"), "application input")
        role_id = request.context.role
        model = PlanningResponse if role_id == ROLE_PLANNING else (
            ObservedRoleResponse if role_id is not None else BenchmarkDecision)
        schema = _specialize(supported_schema(model.model_json_schema()), public,
                             role=role_id is not None)
    return cast(dict[str, JsonValue], schema)
