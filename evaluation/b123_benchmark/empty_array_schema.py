"""Adapt structurally empty arrays without changing the values they allow."""
from __future__ import annotations

import copy
from typing import Any
from b123.response_schema import response_schema_for_request

EMPTY_ARRAY_SIZE = 0
EMPTY_ARRAY_ITEMS = {"type": "string"}


def add_empty_array_items(source: dict[str, Any]) -> tuple[dict[str, Any], list[list[str | int]]]:
    result = copy.deepcopy(source)
    changed: list[list[str | int]] = []
    def visit(value: object, path: list[str | int]) -> None:
        if isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, [*path, index])
        elif isinstance(value, dict):
            if (value.get("type") == "array" and "items" not in value
                    and type(value.get("minItems")) is int and type(value.get("maxItems")) is int
                    and value["minItems"] == value["maxItems"] == EMPTY_ARRAY_SIZE):
                value["items"] = dict(EMPTY_ARRAY_ITEMS)
                changed.append([*path, "items"])
            for key, child in value.items():
                visit(child, [*path, key])
    visit(result, [])
    return result, changed


def schema_for_empty_arrays(request):
    schema, _ = add_empty_array_items(response_schema_for_request(request))
    return schema


def install_response_schema() -> None:
    import b123.runtime
    b123.runtime.response_schema_for_request = schema_for_empty_arrays
