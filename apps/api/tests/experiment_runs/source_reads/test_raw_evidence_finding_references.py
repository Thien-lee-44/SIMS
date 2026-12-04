import asyncio
import json
from types import SimpleNamespace

import pytest

from incident_platform.experiments.runs import run_case as runner
from incident_platform.inference.model import InferenceResult
from incident_platform.output import raw_finding_labels as handles


def test_raw_evidence_finding_links_require_the_original_call_and_order(monkeypatch):
    findings = [{"evaluation": {"evaluation_id": "saved-procedure-result"}, "step_id": step} for step in ("location", "impact")]
    order = [handles.raw_finding_handle("call", i, row) for i, row in enumerate(findings)]
    finding_lookup = {"required": order, "inventory": dict(zip(order, findings))}
    body = {"source_findings": order}
    assert handles.decode_raw_findings(body, "call", finding_lookup) == {"source_findings": findings}
    for bad in (None, findings, order[:1], order[::-1], [order[0], order[0]], ["forged", order[1]]):
        with pytest.raises(ValueError, match="copy every raw evidence finding label in the order supplied"):
            handles.decode_raw_findings({"source_findings": bad}, "call", finding_lookup)
    with pytest.raises(ValueError, match="finding labels differ from those sent to the model"):
        handles.decode_raw_findings(body, "stale", finding_lookup)
    wire = json.dumps(body)
    request = SimpleNamespace(call_id="call", context=SimpleNamespace(role=None, state_version=None),
                              messages=(None, SimpleNamespace(content=json.dumps(
                                  {handles.RAW_FINDING_HANDLES_MATERIAL: finding_lookup}))))
    basis = object()
    original = InferenceResult.model_construct(completion_text=wire)

    def strict(document):
        assert document == {"source_findings": findings}
        return SimpleNamespace(run_id="run", incident_id="incident", basis=basis)

    monkeypatch.setattr(handles, "parse_observed_output", strict)
    case_run = runner._CaseRun.__new__(runner._CaseRun)
    case_run.planning_call_id = request.call_id
    case_run.calls = SimpleNamespace(prefix=(SimpleNamespace(request=request, result=original),))
    case_run.sources = SimpleNamespace(basis=basis, evidence_sources=(), evaluations=(), delivered_receipt_ids=())
    case_run.ids = SimpleNamespace(run_id="run", incident_id="incident")
    case_run.config = SimpleNamespace(common_factors=SimpleNamespace(
        resources=SimpleNamespace(max_calls=10), acceptance=SimpleNamespace(assessor_timeout_ms=60000),
        verifier=SimpleNamespace(timeout_ms=60000)))
    with pytest.raises(runner._CaseRunFailure) as error:
        asyncio.run(case_run.verify())
    assert error.value.code == "MANDATORY_SOURCE_OBSERVATIONS_MISSING"
    assert original.completion_text == wire
