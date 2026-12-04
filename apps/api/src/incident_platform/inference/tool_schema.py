"""Check that tool input schemas link only to schemas in the same document."""

from collections.abc import Mapping
from typing import NoReturn

from incident_platform.contracts.errors import ContractViolation
from incident_platform.inference.model import INFERENCE_REQUEST_INVALID
from incident_platform.inference.port import InferenceRequestError


def _invalid_schema() -> NoReturn:
    raise InferenceRequestError((ContractViolation(
        INFERENCE_REQUEST_INVALID, ("allowed_tools",), "the tool input schema has an invalid reference",
    ),)) from None


def check_tool_schema_refs(value: object, root: Mapping[str, object]) -> None:
    """Check references and follow fields that contain child schemas."""
    if isinstance(value, bool):
        return
    if not isinstance(value, dict):
        _invalid_schema()
    # Follow JSON pointer references inside this document.
    if any(key in value for key in ("$id", "$anchor", "$dynamicRef", "$recursiveRef")):
        _invalid_schema()
    if "$ref" in value:
        reference = value["$ref"]
        if not isinstance(reference, str) or not reference.startswith("#/"):
            _invalid_schema()
        selected: object = root
        for part in reference[2:].split("/"):
            if "~" in part.replace("~0", "").replace("~1", ""):
                _invalid_schema()
            name = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(selected, dict) or name not in selected:
                _invalid_schema()
            selected = selected[name]
        if not isinstance(selected, (dict, bool)):
            _invalid_schema()
    # Only follow keywords whose value describes a schema. Examples and enum values are data.
    for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
        if key in value:
            children = value[key]
            if not isinstance(children, dict):
                _invalid_schema()
            for child in children.values():
                check_tool_schema_refs(child, root)
    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        if key in value:
            children = value[key]
            if not isinstance(children, list):
                _invalid_schema()
            for child in children:
                check_tool_schema_refs(child, root)
    for key in (
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    ):
        if key in value:
            check_tool_schema_refs(value[key], root)
