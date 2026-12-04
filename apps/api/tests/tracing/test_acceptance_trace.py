"""Adversarial saved observations must agree with the actual action lifecycle."""

from dataclasses import replace

import pytest
from test_output_acceptance_with_run_settings import Adapter, binding, configured, limits
from test_raw_evidence_runs import StubValidator, environment

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.run_records import ACTION_TRACE_KIND, TraceRecord
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.tracing.acceptance_trace import check_acceptance_trace
from incident_platform.tracing.model import ComponentActor, FinishedEvent, StartedEvent


@pytest.mark.parametrize("mutation", [
    "finishing", ACCEPTANCE_REJECTED, ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED, "no_result", "no_events", "no_llm",
    "actor", "sequence", "parent", "sources", "no_finish", "order", "no_verification",
    "finish_status", "finish_verdict",
])
async def test_inconsistent_acceptance_trace_is_rejected(mutation: str) -> None:
    attempt = await run_paired_attempt(
        configured(B1), environment(Adapter(), StubValidator()), PairedAttemptLog(),
        trace_limits=limits(), acceptance=binding(),
    )
    record, action, observed = attempt.record, attempt.action_trace, attempt.acceptance
    assert observed is not None and observed.result is not None
    execution = TraceRecord(
        schema_id=ACTION_TRACE_KIND,
            run_id=record.run_id,
        trace_id=record.trace_id, incident_id=record.incident_id,
        scenario_run=attempt.artifacts.scenario_run, reasoning_input=attempt.artifacts.reasoning_input,
        calls=attempt.artifacts.trace,
    )
    events = list(action.events)
    if mutation == "finishing":
        record = record.model_copy(update={"final_outcome": INFORMATION_REQUIRED})
    elif mutation in (ACCEPTANCE_REJECTED, ACCEPTANCE_FAILED, ACCEPTANCE_CANCELLED):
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
