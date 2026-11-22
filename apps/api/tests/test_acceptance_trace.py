"""Adversarial retained observations must agree with the actual action lifecycle."""

from dataclasses import replace

import pytest
from test_b1_pilot_runner import StubValidator, environment
from test_pinned_output_acceptance import Adapter, binding, configured, limits

from incident_platform.experiments.acceptance_trace import check_acceptance_trace
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.experiments.records import TraceRecord
from incident_platform.tracing.model import ComponentActor, FinishedEvent, StartedEvent


@pytest.mark.parametrize("mutation", [
    "terminal", "rejected", "failed", "cancelled", "no_result", "no_events", "no_llm",
    "actor", "sequence", "parent", "sources", "no_finish", "order", "no_verification",
    "finish_status", "finish_verdict",
])
async def test_inconsistent_acceptance_trace_is_rejected(mutation: str) -> None:
    attempt = await run_attempt_v3(
        configured("B1"), environment(Adapter(), StubValidator()), InMemoryAttemptLogV3(),
        trace_limits=limits(), acceptance=binding(),
    )
    record, action, observed = attempt.record, attempt.action_trace, attempt.acceptance
    assert observed is not None and observed.result is not None
    execution = TraceRecord(
        schema_id="trace_record", schema_version="1.0.0", run_id=record.run_id,
        trace_id=record.trace_id, incident_id=record.incident_id,
        scenario_run=attempt.artifacts.scenario_run, reasoning_input=attempt.artifacts.reasoning_input,
        calls=attempt.artifacts.trace,
    )
    events = list(action.events)
    if mutation == "terminal":
        record = record.model_copy(update={"terminal_outcome": "information_required"})
    elif mutation in ("rejected", "failed", "cancelled"):
        observed = replace(observed, result=replace(observed.result, outcome=mutation))
    elif mutation == "no_result":
        observed = replace(observed, result=None)
    elif mutation == "no_verification":
        observed = replace(observed, result=replace(observed.result, verification=None))
    elif mutation == "no_events":
        events = events[:2]
    elif mutation == "no_llm":
        events = events[2:]
    elif mutation == "no_finish":
        events = events[:-1]
    elif mutation == "order":
        events[3] = events[3].model_copy(update={"sequence": events[4].sequence + 1})
    else:
        event = events[-2] if mutation in ("actor", "sequence", "parent", "sources") else events[-1]
        index = -2 if isinstance(event, StartedEvent) else -1
        if mutation == "actor":
            event = event.model_copy(update={"actor": ComponentActor(kind="component", component_id="foreign")})
        elif mutation == "sequence":
            event = event.model_copy(update={"sequence": 0})
        elif mutation == "parent":
            event = event.model_copy(update={"parent_action_id": "foreign"})
        elif mutation == "sources":
            event = event.model_copy(update={"details": event.details.model_copy(update={"source_links": ("foreign",)})})
        else:
            assert isinstance(event, FinishedEvent)
            if mutation == "finish_status":
                details = event.details.model_copy(update={"status": "error"})
            else:
                details = event.details.model_copy(update={"result": event.details.result.model_copy(update={"verdict": "uncertain"})})
            event = event.model_copy(update={"details": details})
        events[index] = event
    action = action.model_copy(update={"events": tuple(events)})
    with pytest.raises(ExportIntegrityError):
        check_acceptance_trace(record, execution, action, observed)
