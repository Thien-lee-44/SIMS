"""Private source events retain strict JSON arrays and source attribute guards."""

import pytest
import rfc8785

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.dev30_source_checkpoint import _Event, _event_bytes


def test_source_event_nested_arrays_nulls_and_canonical_bytes_roundtrip():
    payload = {"expected_sha256": ["one", "two"], "nested": [None, {"values": [False, 1]}]}
    event = _Event(sequence=0, parent_sha256=None, operation="bind", payload=payload)
    raw = _event_bytes(event)
    assert raw == rfc8785.dumps(event.model_dump(mode="json"))
    restored = _Event.model_validate(strict_json_loads(raw))
    assert restored.payload == payload
    assert _event_bytes(restored) == raw


def test_source_event_cannot_erase_constructed_extra_attributes():
    event = _Event(sequence=0, parent_sha256=None, operation="bind", payload={})
    event.__dict__["unregistered"] = "reject"
    with pytest.raises(ValueError):
        _Event.model_validate(event)
    with pytest.raises(ValueError):
        _event_bytes(event)


def test_source_event_rejects_cyclic_json_before_serialization():
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        _Event(sequence=0, parent_sha256=None, operation="bind", payload={"cycle": cyclic})
