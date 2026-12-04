"""Copy source fields and reject invalid data before writing JSON."""

import pytest
from pydantic import BaseModel, ConfigDict

from incident_platform.contracts.errors import INVALID_JSON_VALUE
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH


class ClosedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: bool
    optional: str | None = None


class OpenRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    value: bool


def test_copy_keeps_given_model_fields_and_shared_values_without_cycles() -> None:
    # model_construct reproduces an unchecked object with an absent optional field.
    record = ClosedRecord.model_construct(value=False)
    del record.__dict__["optional"]
    shared = {"record": record, "items": [False, {"saved": "exact"}]}
    raw = {"left": shared, "right": shared}
    result = copy_source_values(raw)
    assert result == {
        "left": {"record": {"value": False}, "items": (False, {"saved": "exact"})},
        "right": {"record": {"value": False}, "items": (False, {"saved": "exact"})},
    }
    shared["items"][1]["saved"] = "changed"
    assert result["left"]["items"][1]["saved"] == "exact"


@pytest.mark.parametrize("variant", ["copy", "extra", "private", "collision"])
def test_original_model_extras_never_drop_or_disclose_values(variant: str) -> None:
    secret = "PRIVATE_TEST_VALUE"
    record = ClosedRecord(value=False)
    if variant == "copy":
        record = record.model_copy(update={"unregistered": secret})
    elif variant == "extra":
        record = OpenRecord(value=False, unregistered=secret)
    elif variant == "private":
        object.__setattr__(record, "__pydantic_private__", {"unregistered": secret})
    else:
        object.__setattr__(record, "__pydantic_extra__", {"value": secret})
    with pytest.raises(SourceCopyError) as rejected:
        copy_source_values({"nested": [record]})
    assert rejected.value.violations[0].code == "extra_forbidden"
    assert rejected.value.violations[0].loc[0:2] == ("nested", 0)
    assert secret not in str(rejected.value)
    assert secret not in str([v.to_dict() for v in rejected.value.violations])


@pytest.mark.parametrize("kind", ["mapping", "list", "model"])
def test_copy_rejects_values_that_point_back_to_a_parent(kind: str) -> None:
    if kind == "mapping":
        raw = {}
        raw["self"] = raw
    elif kind == "list":
        raw = []
        raw.append(raw)
    else:
        raw = ClosedRecord(value=False)
        raw.__dict__["value"] = raw
    with pytest.raises(SourceCopyError) as rejected:
        copy_source_values(raw)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE
    assert "cycle" in rejected.value.violations[0].message


@pytest.mark.parametrize("kind", ["mapping", "attributes", "extra", "private"])
def test_copy_rejects_model_fields_with_invalid_names_or_metadata(kind: str) -> None:
    raw = ClosedRecord(value=False)
    if kind == "mapping":
        raw = {1: "not-a-json-key"}
    elif kind == "attributes":
        raw.__dict__[1] = False
    elif kind == "extra":
        object.__setattr__(raw, "__pydantic_extra__", [])
    else:
        object.__setattr__(raw, "__pydantic_private__", {1: False})
    with pytest.raises(SourceCopyError) as rejected:
        copy_source_values(raw)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE


def test_copy_rejects_excessive_nesting_without_a_recursion_error() -> None:
    raw = {}
    for _ in range(MAX_JSON_DEPTH):
        raw = {"child": raw}
    with pytest.raises(SourceCopyError) as rejected:
        copy_source_values(raw)
    assert rejected.value.violations[0].code == INVALID_JSON_VALUE
    assert "depth" in rejected.value.violations[0].message
