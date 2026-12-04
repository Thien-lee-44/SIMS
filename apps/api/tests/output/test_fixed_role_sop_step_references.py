import json
from types import SimpleNamespace

import pytest

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.output.sop_reply_labels import decode_sop_step_handles, sop_step_handle


def test_sop_step_labels_match_the_original_call_and_citation() -> None:
    target = {"evaluation": {"evaluation_id": "selected-eval"}, "step_ref": {"step_id": "impact"}}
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
        with pytest.raises(ValueError, match="unknown step label"):
            decode_sop_step_handles(body(bad), "call-a", inventory)
    with pytest.raises(ValueError, match="labels differ from those sent to the model"):
        decode_sop_step_handles(raw, "call-b", inventory)
    with pytest.raises(ValueError, match="labels differ from those sent to the model"):
        decode_sop_step_handles(raw, "call-a", {handle: wrong})


async def test_verifier_reads_sop_step_labels_from_the_original_plan_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments.runs import run_case as runner
    from incident_platform.inference.model import InferenceResult
    from incident_platform.output import planning_evidence
    from incident_platform.output import sop_reply_labels as aliases

    citation = {"evaluation": {"evaluation_id": "selected-eval"}, "step_ref": {"step_id": "impact"}}
    label = aliases.sop_step_handle("planning-call", citation)
    reply_text = json.dumps(
        {"assessment": {"claims": [{"sop_refs": [label]}]}, "proposed_actions": []}
    )
    material = json.dumps({aliases.SOP_HANDLES_MATERIAL: {label: citation}})
    request = SimpleNamespace(
        context=SimpleNamespace(role=ROLE_PLANNING),
        call_id="planning-call",
        messages=(None, SimpleNamespace(role="user", content=material)),
    )
    basis = object()
    saved_output = SimpleNamespace(run_id="run", incident_id="incident", basis=basis)
    checked_replies = []

    def check_reply(document):
        assert document["assessment"]["claims"][0]["sop_refs"] == [citation]
        checked_replies.append(document)
        return saved_output

    monkeypatch.setattr(aliases, "parse_observed_output", check_reply)
    monkeypatch.setattr(planning_evidence, "parse_observed_output", check_reply)
    original = InferenceResult.model_construct(completion_text=reply_text)
    attempt = runner._CaseRun.__new__(runner._CaseRun)
    attempt.planning_call_id = request.call_id
    attempt.calls = SimpleNamespace(prefix=(SimpleNamespace(request=request, result=original),))
    attempt.sources = SimpleNamespace(
        basis=basis, evidence_sources=(), evaluations=(), delivered_receipt_ids=()
    )
    attempt.ids = SimpleNamespace(run_id="run", incident_id="incident")
    attempt.config = SimpleNamespace(
        common_factors=SimpleNamespace(
            resources=SimpleNamespace(max_calls=10),
            acceptance=SimpleNamespace(assessor_timeout_ms=75_000),
            verifier=SimpleNamespace(timeout_ms=60_000),
        )
    )
    # The next check still requires the original source records.
    with pytest.raises(runner._CaseRunFailure) as rejected:
        await attempt.verify()
    assert rejected.value.code == "MANDATORY_SOURCE_OBSERVATIONS_MISSING"
    assert len(checked_replies) == 1
    assert original.completion_text == reply_text
