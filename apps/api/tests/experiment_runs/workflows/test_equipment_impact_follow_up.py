from types import SimpleNamespace as Object

from test_run_output_source_checks import setup

from incident_platform.experiments.storage.run_records import RUN_COMPLETED
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_OFF
from incident_platform.experiments.runs.handoff_summary import render_handoff_for_review
from incident_platform.sop.location_evaluation_io import case_evaluation_reference


async def test_impact_questions_use_current_required_sop() -> None:
    _, context, case_sources, _ = setup(raw=False)
    original = await case_sources.verify_receipt("read-receipt")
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
    context = context.model_copy(update={"sop_evaluations": (case_evaluation_reference(updated),)})
    record = Object(execution_status=RUN_COMPLETED, final_outcome="human_handoff", final_basis=context.basis,
                    run_id=context.run_id, incident_id=context.incident_id,
                    scenario_instance_id="synthetic-case", dt_condition=DIGITAL_TWIN_OFF)
    receipt = Object(receipt_id="read-receipt", basis=context.basis, context=original.context,
                     case_id="synthetic-case", dt_mode=DIGITAL_TWIN_OFF, observation=Object(artifact=updated))
    result = Object(outcome="human_handoff", output=None)
    attempt = Object(record=record, acceptance=Object(context=context, result=result), source_receipts=(receipt,))
    rendered = render_handoff_for_review(attempt)
    assert rendered is not None
    follow_up = [q for q in rendered["operator_follow_up"] if q.get("requirement_id") in ids]
    assert [x["requirement_id"] for x in follow_up] == list(ids[:2])
    assert [x["question"] for x in follow_up] == [
        "Which service, load, or operational function is affected?", "Has dependency review been requested?",
    ]
    assert all(x["source"] == "current_verified_sop_requirements" and x["status"] == "missing" for x in follow_up)
    assert result.outcome == HUMAN_HANDOFF and result.output is None

    receipt.observation.artifact = evaluation  # stale artifact does not match accepted reference
    assert render_handoff_for_review(attempt) is None
    receipt.observation.artifact = updated
    attempt.source_receipts = ()
    assert render_handoff_for_review(attempt) is None
