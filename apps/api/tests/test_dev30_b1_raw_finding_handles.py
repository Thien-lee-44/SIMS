import asyncio
import json
from types import SimpleNamespace

import pytest

from incident_platform.experiments import observed_attempt_runner as runner
from incident_platform.inference.model import InferenceResult
from incident_platform.output import observed_raw_finding_handles as handles


def test_b1_raw_finding_wire_finalization_requires_exact_owner_and_order(monkeypatch):
    findings = [{"evaluation": {"evaluation_id": "owned-eval"}, "step_id": step} for step in ("location", "impact")]
    order = [handles.raw_finding_handle("call", i, row) for i, row in enumerate(findings)]
    projection = {"required": order, "inventory": dict(zip(order, findings))}
    body = {"source_findings": order}
    assert handles.decode_raw_findings(body, "call", projection) == {"source_findings": findings}
    for bad in (None, findings, order[:1], order[::-1], [order[0], order[0]], ["forged", order[1]]):
        with pytest.raises(ValueError, match="exactly match"):
            handles.decode_raw_findings({"source_findings": bad}, "call", projection)
    with pytest.raises(ValueError, match="original planning request"):
        handles.decode_raw_findings(body, "stale", projection)
    wire = json.dumps(body)
    request = SimpleNamespace(call_id="call", context=SimpleNamespace(role=None, state_version=None),
                              messages=(None, SimpleNamespace(content=json.dumps(
                                  {handles.RAW_FINDING_HANDLES_MATERIAL: projection}))))
    basis = object()
    original = InferenceResult.model_construct(completion_text=wire)

    def strict(document):
        assert document == {"source_findings": findings}
        return SimpleNamespace(run_id="run", incident_id="incident", basis=basis)

    monkeypatch.setattr(handles, "parse_observed_output", strict)
    owner = runner._Attempt.__new__(runner._Attempt)
    owner.planning_call_id = request.call_id
    owner.calls = SimpleNamespace(prefix=(SimpleNamespace(request=request),), result_for=lambda call: original)
    owner.sources = SimpleNamespace(basis=basis, evaluations=(), delivered_receipt_ids=())
    owner.ids = SimpleNamespace(run_id="run", incident_id="incident")
    owner.config = SimpleNamespace(common_factors=SimpleNamespace(
        resources=SimpleNamespace(max_calls=10), acceptance=SimpleNamespace(assessor_timeout_ms=60000),
        verifier=SimpleNamespace(timeout_ms=60000)))
    with pytest.raises(runner._AttemptFailure) as error:
        asyncio.run(owner.verify())
    assert error.value.code == "MANDATORY_SOURCE_OBSERVATIONS_MISSING"
    assert original.completion_text == wire
