"""Build provider JSON constraints from the application's checked response model."""

from collections.abc import Mapping
from copy import deepcopy

from pydantic import BaseModel, JsonValue


def response_json_schema(model: type[BaseModel]) -> dict[str, JsonValue]:
    """Keep strict object fields; leave unsupported scalar checks to the model validator."""
    schema: dict[str, JsonValue] = deepcopy(model.model_json_schema())

    def visit(node: JsonValue) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        elif isinstance(node, dict):
            # Pydantic tagged unions use oneOf. The literal discriminator keeps
            # branches disjoint; the provider supports anyOf instead.
            if "oneOf" in node:
                discriminator = node.get("discriminator")
                if not isinstance(discriminator, dict) or "propertyName" not in discriminator:
                    raise ValueError("A response union needs a literal discriminator.")
                node["anyOf"] = node.pop("oneOf")
                del node["discriminator"]
            node.pop("minLength", None)
            node.pop("maxLength", None)
            if node.get("type") == "array" and "items" not in node:
                # Pydantic's empty tuple omits items. The provider still needs
                # an item type; maxItems=0 preserves the empty-only contract.
                if node.get("maxItems") != 0:
                    raise ValueError("A response array needs a declared item schema.")
                node["items"] = {"type": "null"}
            if node.get("type") == "object":
                properties = node.get("properties")
                required = node.get("required")
                if (node.get("additionalProperties") is not False
                    or not isinstance(properties, dict) or not isinstance(required, list)
                    or set(required) != set(properties)):
                    raise ValueError("A structured response needs closed, required object fields.")
            for key, value in node.items():
                if key in ("properties", "$defs") and isinstance(value, dict):
                    for child in value.values():
                        visit(child)
                elif key not in ("discriminator", "const", "enum"):
                    visit(value)

    visit(schema)
    return schema


def fix_response_fields(
    schema: dict[str, JsonValue], fields: Mapping[str, JsonValue],
) -> dict[str, JsonValue]:
    """Constrain app-supplied identity fields before generation; never repair a reply."""
    result = deepcopy(schema)
    definitions = result.get("$defs", {})
    properties = result.get("properties")
    if not isinstance(definitions, dict) or not isinstance(properties, dict):
        raise TypeError("A response schema needs object properties.")

    def fixed(node: JsonValue, value: JsonValue) -> dict[str, JsonValue]:
        if not isinstance(node, dict):
            raise TypeError("The response field has no schema.")
        target = deepcopy(node)
        ref = target.pop("$ref", None)
        if ref is not None:
            if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
                raise ValueError("Only a declared response definition can be selected.")
            definition = definitions.get(ref.removeprefix("#/$defs/"))
            if not isinstance(definition, dict):
                raise ValueError("The response definition is missing.")
            target = {**deepcopy(definition), **target}
        if isinstance(value, dict):
            children = target.get("properties")
            if not isinstance(children, dict) or set(children) != set(value):
                raise ValueError("The assigned response object has different fields.")
            target["properties"] = {key: fixed(children[key], item) for key, item in value.items()}
        elif isinstance(value, list):
            raise TypeError("Assigned identity fields cannot be lists.")
        else:
            target["enum"] = [value]
        return target

    for name, value in fields.items():
        if name not in properties:
            raise ValueError("The assigned response field is not declared.")
        properties[name] = fixed(properties[name], value)
    return result
