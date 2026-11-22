from types import SimpleNamespace as Object

from incident_platform.experiments.dev30_handoff import render_owned_handoff_observations
from incident_platform.sop.location_io import evaluation_reference_v2
from test_observed_output import setup


async def test_owned_impact_questions_use_only_exact_current_mandatory_sop() -> None:
    _, context, owner, _ = setup(raw=False)
    original = await owner.verify_receipt("read-receipt")
    evaluation = original.observation.artifact
    old_step = evaluation.steps[0]
    original_item = old_step.requirements[0]
    ids = ("req-impact_unknown", "req-dependency_review_requested", "req-restoration_requested")
    items = tuple(original_item.model_copy(update={
        "requirement_id": name, "status": "missing", "value": None,
        "source_refs": (), "conflict_refs": (), "reason_code": "SOURCE_MISSING",
    }) for name in ids)
    step = old_step.model_copy(update={"requirements": items, "mandatory_unknown": ids[:2]})
    updated = evaluation.model_copy(update={"steps": (step,)})
    context = context.model_copy(update={"sop_evaluations": (evaluation_reference_v2(updated),)})
    record = Object(execution_status="completed", terminal_outcome="human_handoff", final_basis=context.basis,
                    run_id=context.run_id, incident_id=context.incident_id,
                    scenario_instance_id="synthetic-case", dt_condition="off")
    receipt = Object(receipt_id="read-receipt", basis=context.basis, context=original.context,
                     case_id="synthetic-case", dt_mode="off", observation=Object(artifact=updated))
    result = Object(outcome="human_handoff", output=None)
    attempt = Object(record=record, acceptance=Object(context=context, result=result), source_receipts=(receipt,))
    rendered = render_owned_handoff_observations(attempt)
    assert rendered is not None
    follow_up = [q for q in rendered["operator_follow_up"] if q.get("requirement_id") in ids]
    assert [x["requirement_id"] for x in follow_up] == list(ids[:2])
    assert [x["question"] for x in follow_up] == [
        "Which service, load, or operational function is affected?", "Has dependency review been requested?",
    ]
    assert all(x["source"] == "current_verified_sop_requirements" and x["status"] == "missing" for x in follow_up)
    assert result.outcome == "human_handoff" and result.output is None

    receipt.observation.artifact = evaluation  # stale artifact does not match accepted reference
    assert render_owned_handoff_observations(attempt) is None
    receipt.observation.artifact = updated
    attempt.source_receipts = ()
    assert render_owned_handoff_observations(attempt) is None
