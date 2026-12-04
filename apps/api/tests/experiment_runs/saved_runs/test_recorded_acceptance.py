"""Check that assessment records keep the original outcome."""

import asyncio
import json

import pytest
from test_action_trace_runtime import new_session
from test_shared_output_acceptance import Recorder, raw_setup
from trace_test_data import trace_doc

from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.experiments.runs.check_tool_output import observe_common_acceptance
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.tracing.model import (
    RAW_EVIDENCE_TRACE_BASIS,
    AvailableInput,
    DecisionResult,
    FinishedEvent,
    InputRef,
    RawEvidenceBasis,
)


@pytest.mark.parametrize("outcome", ["supported", "unsupported", "uncertain", "error", "cancel", "invalid"])
async def test_original_acceptance_trace_keeps_success_failure_and_cancellation(outcome):
    _env, output, context, binding, assessor = raw_setup()
    document = trace_doc(sealed=False)
    document.update(run_id=context.run_id, incident_id=context.incident_id)
    trace = new_session(document)
    recorder = Recorder()
    reference = InputRef(input_id="original-candidate", representation="structured_output")
    basis = RawEvidenceBasis(kind=RAW_EVIDENCE_TRACE_BASIS, state_version=None,
        input=AvailableInput(status="available", reference=InputRef(input_id="original-raw", representation="raw_evidence_sequence")))
    cancellation = asyncio.CancelledError("original independent cancellation")
    checks = []

    async def current():
        checks.append(True)

    if outcome in ("error", "cancel"):
        async def fail(claims):
            raise cancellation if outcome == "cancel" else ValueError("independent failure")
        assessor.assess = fail
    elif outcome != "invalid":
        assessor.status = outcome
    candidate = "{}" if outcome == "invalid" else json.dumps(output)
    if outcome == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await observe_common_acceptance(candidate, context, binding=binding, recorder=recorder,
                trace=trace, basis=basis, candidate=reference, saved_state=None, verify_current=current)
        # A cancelled child task is surfaced by shield as cancellation, never success.
    else:
        result = await observe_common_acceptance(candidate, context, binding=binding, recorder=recorder,
            trace=trace, basis=basis, candidate=reference, saved_state=None, verify_current=current)
        assert result == recorder.results[0]
        assert len(checks) == 2
    observed, = recorder.results
    assert observed.outcome == {"supported": ACCEPTED_RECOMMENDATION, "unsupported": HUMAN_HANDOFF,
        "uncertain": HUMAN_HANDOFF, "error": ACCEPTANCE_FAILED, "cancel": ACCEPTANCE_CANCELLED, "invalid": ACCEPTANCE_REJECTED}[outcome]
    decision_state = [event.details.result for event in trace.read_trace().events
                if isinstance(event, FinishedEvent) and isinstance(event.details.result, DecisionResult)]
    assert bool(decision_state) == (outcome in ("supported", "unsupported", "uncertain"))
    assert all(value.disposition == "proposal" for value in decision_state)


@pytest.mark.parametrize("supported", [False, True])
async def test_reading_saved_acceptance_keeps_verdicts_without_reassessment(supported):
    from incident_platform.output.reference_acceptance import assess_common_output
    from incident_platform.output.tool_run_acceptance import (
        common_acceptance_record,
        load_common_acceptance_record,
    )

    _, output, context, binding, assessor = raw_setup()
    assessor.status = "supported" if supported else "uncertain"
    result = await assess_common_output(output, context, binding=binding, recorder=Recorder())
    record = common_acceptance_record(context, result)
    restored = load_common_acceptance_record(record.model_dump_json())
    assert restored == record and restored.result.restored() == result
    assert assessor.calls == 1


@pytest.mark.parametrize("fault", ["shape", "result_basis", "output_basis"])
async def test_observation_reader_rejects_foreign_basis_without_inventing_acceptance(fault):
    from incident_platform.output.reference_acceptance import assess_common_output
    from incident_platform.output.tool_run_acceptance import (
        common_acceptance_record,
        parse_common_acceptance_record,
    )

    _, output, context, binding, _ = raw_setup()
    result = await assess_common_output(output, context, binding=binding, recorder=Recorder())
    document = common_acceptance_record(context, result).model_dump(mode="json")
    if fault == "shape":
        document = []
    else:
        basis = document["result"]["basis"] if fault == "result_basis" else document["result"]["output"]["basis"]
        basis["scope"]["selection"]["selection_id"] = "other-selection"
    with pytest.raises((ValueError, TypeError)):
        parse_common_acceptance_record(document)
