"""Actual independent assessment outcomes are captured without terminal promotion."""

import asyncio
import json

import pytest
from test_action_trace_runtime import new_session
from test_common_output3 import Recorder, raw_setup
from trace_fixtures import trace_doc

from incident_platform.experiments.common_tool_acceptance import observe_common_acceptance
from incident_platform.tracing.model import (
    AvailableInput,
    FinishedEvent,
    InputRef,
    RawEvidenceBasis,
    TerminalResult,
)


@pytest.mark.parametrize("outcome", ["supported", "unsupported", "uncertain", "error", "cancel", "invalid"])
async def test_original_acceptance_trace_preserves_success_failure_and_cancellation(outcome):
    _env, output, context, binding, assessor = raw_setup()
    document = trace_doc(sealed=False)
    document.update(run_id=context.run_id, incident_id=context.incident_id)
    trace = new_session(document)
    recorder = Recorder()
    reference = InputRef(input_id="original-candidate", representation="structured_output")
    basis = RawEvidenceBasis(kind="raw_evidence", state_version=None,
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
                trace=trace, basis=basis, candidate=reference, retained_state=None, verify_current=current)
        # A cancelled child task is surfaced by shield as cancellation, never success.
    else:
        result = await observe_common_acceptance(candidate, context, binding=binding, recorder=recorder,
            trace=trace, basis=basis, candidate=reference, retained_state=None, verify_current=current)
        assert result == recorder.results[0]
        assert len(checks) == 2
    observed, = recorder.results
    assert observed.outcome == {"supported": "accepted_recommendation", "unsupported": "human_handoff",
        "uncertain": "human_handoff", "error": "failed", "cancel": "cancelled", "invalid": "rejected"}[outcome]
    terminal = [event.details.result for event in trace.snapshot().events
                if isinstance(event, FinishedEvent) and isinstance(event.details.result, TerminalResult)]
    assert bool(terminal) == (outcome in ("supported", "unsupported", "uncertain"))
    assert all(value.disposition == "proposal" for value in terminal)


@pytest.mark.parametrize("supported", [False, True])
async def test_common_observation_round_trip_keeps_original_judgments_without_new_assessment(supported):
    from incident_platform.experiments.common_acceptance_record import (
        common_acceptance_record,
        load_common_acceptance_record,
    )
    from incident_platform.output.common_acceptance import assess_common_output

    _, output, context, binding, assessor = raw_setup()
    assessor.status = "supported" if supported else "uncertain"
    result = await assess_common_output(output, context, binding=binding, recorder=Recorder())
    record = common_acceptance_record(context, result)
    restored = load_common_acceptance_record(record.model_dump_json())
    assert restored == record and restored.result.restored() == result
    assert assessor.calls == 1


@pytest.mark.parametrize("fault", ["shape", "result_basis", "output_basis"])
async def test_observation_reader_rejects_foreign_basis_without_inventing_acceptance(fault):
    from incident_platform.experiments.common_acceptance_record import (
        common_acceptance_record,
        parse_common_acceptance_record,
    )
    from incident_platform.output.common_acceptance import assess_common_output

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
