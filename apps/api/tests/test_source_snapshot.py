"""Source-preserving detachment and rejection before domain serialization."""

import pytest
from pydantic import BaseModel, ConfigDict

from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH


class ClosedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: bool
    optional: str | None = None


class OpenRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    value: bool


def test_snapshot_preserves_supplied_model_presence_and_shared_noncircular_data() -> None:
    # model_construct reproduces an unchecked object with an omitted optional field.
    record = ClosedRecord.model_construct(value=False)
    del record.__dict__["optional"]
    shared = {"record": record, "items": [False, {"retained": "exact"}]}
    raw = {"left": shared, "right": shared}
    result = source_snapshot(raw)
    assert result == {
        "left": {"record": {"value": False}, "items": (False, {"retained": "exact"})},
        "right": {"record": {"value": False}, "items": (False, {"retained": "exact"})},
    }
    shared["items"][1]["retained"] = "changed"
    assert result["left"]["items"][1]["retained"] == "exact"


@pytest.mark.parametrize("variant", ["copy", "extra", "private", "collision"])
def test_original_model_extras_never_drop_or_disclose_values(variant: str) -> None:
    secret = "SNAPSHOT-SECRET-MUST-NOT-LEAK"
    record = ClosedRecord(value=False)
    if variant == "copy":
        record = record.model_copy(update={"unregistered": secret})
    elif variant == "extra":
        record = OpenRecord(value=False, unregistered=secret)
    elif variant == "private":
        object.__setattr__(record, "__pydantic_private__", {"unregistered": secret})
    else:
        object.__setattr__(record, "__pydantic_extra__", {"value": secret})
    with pytest.raises(SourceSnapshotError) as rejected:
        source_snapshot({"nested": [record]})
    assert rejected.value.violations[0].code == "extra_forbidden"
    assert rejected.value.violations[0].loc[0:2] == ("nested", 0)
    assert secret not in str(rejected.value)
    assert secret not in str([v.to_dict() for v in rejected.value.violations])


@pytest.mark.parametrize("kind", ["mapping", "list", "model"])
def test_snapshot_rejects_actual_ancestor_cycles(kind: str) -> None:
    if kind == "mapping":
        raw = {}
        raw["self"] = raw
    elif kind == "list":
        raw = []
        raw.append(raw)
    else:
        raw = ClosedRecord(value=False)
        raw.__dict__["value"] = raw
    with pytest.raises(SourceSnapshotError) as rejected:
        source_snapshot(raw)
    assert rejected.value.violations[0].code == "INVALID_JSON_VALUE"
    assert "cycle" in rejected.value.violations[0].message


@pytest.mark.parametrize("kind", ["mapping", "attributes", "extra", "private"])
def test_snapshot_rejects_nonstring_or_malformed_model_metadata(kind: str) -> None:
    raw = ClosedRecord(value=False)
    if kind == "mapping":
        raw = {1: "not-a-json-key"}
    elif kind == "attributes":
        raw.__dict__[1] = False
    elif kind == "extra":
        object.__setattr__(raw, "__pydantic_extra__", [])
    else:
        object.__setattr__(raw, "__pydantic_private__", {1: False})
    with pytest.raises(SourceSnapshotError) as rejected:
        source_snapshot(raw)
    assert rejected.value.violations[0].code == "INVALID_JSON_VALUE"


def test_snapshot_rejects_excessive_depth_without_recursion_failure() -> None:
    raw = {}
    for _ in range(MAX_JSON_DEPTH):
        raw = {"child": raw}
    with pytest.raises(SourceSnapshotError) as rejected:
        source_snapshot(raw)
    assert rejected.value.violations[0].code == "INVALID_JSON_VALUE"
    assert "depth" in rejected.value.violations[0].message
