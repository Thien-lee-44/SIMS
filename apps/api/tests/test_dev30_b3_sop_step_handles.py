import pytest

from incident_platform.output.observed_sop_handles import decode_sop_step_handles, sop_step_handle


def test_b3_sop_step_handles_bind_exact_citation_and_original_call():
    target = {"evaluation": {"evaluation_id": "owned-eval"}, "step_ref": {"step_id": "impact"}}
    other = {"evaluation": {"evaluation_id": "other-eval"}, "step_ref": {"step_id": "impact"}}
    handle = sop_step_handle("call-a", target)
    other_handle = sop_step_handle("call-a", other)
    inventory = {handle: target, other_handle: other}
    findings = [{"evaluation": target["evaluation"], "step_id": "impact"}]

    def body(ref):
        return {"assessment": {"claims": [{"sop_refs": [ref]}]}, "proposed_actions": [{"sop_refs": [ref]}],
                "source_findings": findings}

    raw = body(handle)
    decoded = decode_sop_step_handles(raw, "call-a", inventory)
    assert decoded["assessment"]["claims"][0]["sop_refs"] == [target]
    assert decoded["proposed_actions"][0]["sop_refs"] == [target]
    assert decoded["source_findings"] == findings and raw == body(handle)
    wrong = target | {"evaluation": {"evaluation_id": "wrong-eval"}}
    for bad in ("sop-unknown", sop_step_handle("call-b", target), wrong, target):
        with pytest.raises(ValueError, match="unknown or non-handle"):
            decode_sop_step_handles(body(bad), "call-a", inventory)
    with pytest.raises(ValueError, match="inventory does not match"):
        decode_sop_step_handles(raw, "call-b", inventory)
    with pytest.raises(ValueError, match="inventory does not match"):
        decode_sop_step_handles(raw, "call-a", {handle: wrong})


def test_b3_verify_reuses_named_planning_call_handle_inventory(monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from incident_platform.experiments import observed_attempt_runner as runner
    from incident_platform.inference.model import InferenceResult
    from incident_platform.output import observed_sop_handles as aliases

    citation = {"evaluation": {"evaluation_id": "owner-eval"}, "step_ref": {"step_id": "impact"}}
    handle = aliases.sop_step_handle("planning-call", citation)
    wire = json.dumps({"assessment": {"claims": [{"sop_refs": [handle]}]}, "proposed_actions": []})
    material = json.dumps({aliases.SOP_HANDLES_MATERIAL: {handle: citation}})
    request = SimpleNamespace(context=SimpleNamespace(role="planning"), call_id="planning-call",
                              messages=(None, SimpleNamespace(content=material)))
    basis = object()
    canonical = SimpleNamespace(run_id="run", incident_id="incident", basis=basis)

    def strict(document):
        assert document["assessment"]["claims"][0]["sop_refs"] == [citation]
        return canonical

    monkeypatch.setattr(aliases, "parse_observed_output", strict)
    monkeypatch.setattr(runner, "parse_observed_output",
                        lambda _wire: pytest.fail("raw wire alias bypassed owned decoder"))
    original = InferenceResult.model_construct(completion_text=wire)
    owner = runner._Attempt.__new__(runner._Attempt)
    owner.planning_call_id = request.call_id
    owner.calls = SimpleNamespace(prefix=(SimpleNamespace(request=request),),
                                  result_for=lambda call: original)
    owner.sources = SimpleNamespace(basis=basis, evaluations=(), delivered_receipt_ids=())
    owner.ids = SimpleNamespace(run_id="run", incident_id="incident")
    owner.config = SimpleNamespace(common_factors=SimpleNamespace(
        resources=SimpleNamespace(max_calls=10), acceptance=SimpleNamespace(assessor_timeout_ms=75000),
        verifier=SimpleNamespace(timeout_ms=60000)))
    # Exact preflight succeeded; missing untouched source is the expected next strict gate.
    with pytest.raises(runner._AttemptFailure) as error:
        asyncio.run(owner.verify())
    assert error.value.code == "MANDATORY_SOURCE_OBSERVATIONS_MISSING"
    assert original.completion_text == wire
