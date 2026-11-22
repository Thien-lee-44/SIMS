from types import SimpleNamespace
import json

import pytest

from incident_platform.output import observed_sop_handles as aliases


def test_finding_wire_requires_exact_complete_order_and_original_call(monkeypatch):
    rows = [{"evaluation": {"artifact_sha256": "a" * 64}, "step_id": step} for step in ("impact", "handoff")]
    order = [aliases.source_finding_handle("plan-call", i, row) for i, row in enumerate(rows)]
    material = {aliases.SOP_HANDLES_MATERIAL: {},
                aliases.FINDING_HANDLES_MATERIAL: {"required": order, "inventory": dict(zip(order, rows))}}

    def request(call, scope=material):
        return SimpleNamespace(call_id=call, context=SimpleNamespace(role="planning"),
                               messages=(None, SimpleNamespace(content=json.dumps(scope))))

    def parse(findings, original):
        return aliases.parse_owned_planning_output({"source_findings": findings, "proposed_actions": []}, original)

    def strict(document):
        assert document["source_findings"] == rows
        return document

    monkeypatch.setattr(aliases, "parse_observed_output", strict)
    assert parse(order, request("plan-call"))["source_findings"] == rows
    for invalid in (order[:1], list(reversed(order)), [order[0]] * 2, rows, [*order[:1], "f-forged"], None):
        with pytest.raises(ValueError, match="exactly match"):
            parse(invalid, request("plan-call"))
    with pytest.raises(ValueError, match="differs from original call"):
        parse(order, request("old-call"))
    old = {aliases.SOP_HANDLES_MATERIAL: {}}
    assert parse(rows, request("plan-call", old))["source_findings"] == rows
    with pytest.raises(AssertionError):
        parse(order, request("plan-call", old))
