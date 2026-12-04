"""Original acceptance observations cannot acquire content or a different run outcome."""

from dataclasses import replace

import pytest

from incident_platform.contracts.incident_reply import (
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.acceptance_record import ObservedViolation


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize("decision", ["recommend_action", "request_information", "human_handoff"])
@pytest.mark.parametrize("status", ["supported", "uncertain", "unsupported"])
async def test_original_result_consistency_uses_actual_common_acceptance(representation, decision, status):
    from output_test_data import CurrentEvaluations, make_test_output
    from raw_evidence_source_setup import Environment
    from sop_evaluation_test_setup import evidence
    from test_shared_output_acceptance import Recorder, raw_setup

    from incident_platform.experiments.runs.verified_tool_run import _check_original_acceptance
    from incident_platform.output.check_output_references import CommonSources
    from incident_platform.output.model import STATUS_FOR_RECOMMENDED_DECISION
    from incident_platform.output.reference_acceptance import assess_common_output
    from incident_platform.output.reference_output import RawUnresolvedFinding
    from incident_platform.output.reference_output_context import (
        CommonOutputContext,
        parse_common_output,
    )
    from incident_platform.output.tool_run_acceptance import common_acceptance_record

    _env, candidate, context, binding, assessor = raw_setup(
        Environment(records=[evidence({})]) if decision == "request_information" else None)
    if decision == "request_information":
        evaluation = _env.service.check_saved_context(context.sop_evaluations[0])
        candidate["proposed_actions"] = []
        candidate["raw_source_findings"] = [RawUnresolvedFinding(
            evaluation=context.sop_evaluations[0], step_id=step.step_id, finding=finding).model_dump()
            for step in evaluation.steps for finding in step.requirements
            if finding.requirement_id in step.mandatory_unknown]
    saved_state = None
    if representation == "state":
        value = make_test_output(records=[evidence({})]) if decision == "request_information" else make_test_output()
        candidate = value.output
        candidate.update(schema_id="output_with_context", raw_source_findings=[])
        context = CommonOutputContext(schema_id="output_context",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=context.bundle)
        binding = replace(binding, sources=CommonSources(state_sources=value.sources,
            state_evaluation_reader=CurrentEvaluations(value)))
        saved_state = value.state
    candidate["recommended_decision"] = decision
    candidate["outcome"].update(status=STATUS_FOR_RECOMMENDED_DECISION[decision],
        operator_decision_requested="Original candidate handoff request." if decision == HUMAN_HANDOFF else None)
    assessor.status = status
    result = await assess_common_output(candidate, context, binding=binding,
        recorder=Recorder(), saved_state=saved_state)
    record = common_acceptance_record(context, result)
    candidate = parse_common_output(candidate)
    _check_original_acceptance(record, candidate)
    assert assessor.calls == 1
    assert (result.output is not None) == (status == "supported")
    if result.output is None:
        edits = ({"output": candidate}, {"outcome": INFORMATION_REQUIRED}, {"verification": None},
                 {"operator_decision_requested": "Invented fallback request."})
    else:
        edits = ({"output": None}, {"outcome": ACCEPTANCE_FAILED}, {"verification": None},
                 {"operator_decision_requested": "Invented accepted request."},
                 {"violations": (ObservedViolation(code="INVENTED", loc=(), message="not observed"),)})
    for change in edits:
        with pytest.raises(ValueError):
            _check_original_acceptance(record.model_copy(update={"result": record.result.model_copy(update=change)}), candidate)
    assert assessor.calls == 1  # Pure structural checks do not reassess.


@pytest.mark.parametrize("outcome", [ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED, ACCEPTANCE_REJECTED])
async def test_actual_nonaccepted_observations_cannot_acquire_semantic_approval(outcome):
    import asyncio

    from test_shared_output_acceptance import Recorder, raw_setup

    from incident_platform.experiments.runs.verified_tool_run import _check_original_acceptance
    from incident_platform.output.reference_acceptance import assess_common_output
    from incident_platform.output.reference_output_context import parse_common_output
    from incident_platform.output.tool_run_acceptance import common_acceptance_record

    _env, candidate, context, binding, _assessor = raw_setup()
    original = parse_common_output(candidate)
    recorder = Recorder()

    class Failure:
        async def assess(self, claims):
            if outcome == ACCEPTANCE_CANCELLED:
                raise asyncio.CancelledError()
            raise RuntimeError("private provider detail")

    binding = replace(binding, assessor=Failure())
    if outcome == ACCEPTANCE_REJECTED:
        candidate = {**candidate, "claims": []}
    if outcome == ACCEPTANCE_CANCELLED:
        with pytest.raises(asyncio.CancelledError):
            await assess_common_output(candidate, context, binding=binding, recorder=recorder)
        result = recorder.results[-1]
    else:
        result = await assess_common_output(candidate, context, binding=binding, recorder=recorder)
    assert result.outcome == outcome
    observed = common_acceptance_record(context, result)
    _check_original_acceptance(observed, original)
    with pytest.raises(ValueError):
        _check_original_acceptance(observed.model_copy(update={"result": observed.result.model_copy(
            update={"output": original})}), original)
    if outcome == ACCEPTANCE_REJECTED:
        with pytest.raises(ValueError, match="saved violations"):
            _check_original_acceptance(observed.model_copy(update={"result": observed.result.model_copy(
                update={"violations": ()})}), original)
