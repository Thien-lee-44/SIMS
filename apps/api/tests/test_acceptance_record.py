"""Observed output2 companion roundtrips actual simulated B1/B2 acceptance."""

import json

import pytest
from test_b1_pilot_runner import StubValidator, environment
from test_pinned_output_acceptance import Adapter, binding, configured, limits

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.experiments.acceptance_record import (
    acceptance_record,
    load_acceptance_record,
)
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.experiments.records import ExperimentRecordError


@pytest.mark.parametrize("flag", ["B1", "B2"])
@pytest.mark.parametrize("invalid", [False, True])
async def test_observed_companion_exact_roundtrip(flag: str, invalid: bool) -> None:
    attempt = await run_attempt_v3(
        configured(flag), environment(Adapter(invalid=invalid), StubValidator()),
        InMemoryAttemptLogV3(), trace_limits=limits(), acceptance=binding(),
    )
    assert attempt.acceptance is not None
    record = acceptance_record(
        attempt.record.run_id, attempt.record.incident_id, attempt.acceptance,
    )
    restored = load_acceptance_record(record.model_dump_json())
    assert restored.restored() == attempt.acceptance
    assert restored.context is not None
    assert restored.context.basis.kind == ("raw_evidence" if flag == "B1" else "state")
    doc = record.model_dump(mode="json")
    doc["schema_version"] = "1.1.0"
    with pytest.raises(EnvelopeError):
        load_acceptance_record(json.dumps(doc))
    doc["schema_version"] = "1.0.0"
    doc["run_id"] = "different-run"
    with pytest.raises(ExperimentRecordError):
        load_acceptance_record(json.dumps(doc))


@pytest.mark.parametrize("mutation", ["not_object", "no_context", "no_observation", "policy", "basis"])
async def test_companion_rejects_inconsistent_scope_or_retains_unstarted(mutation: str) -> None:
    from incident_platform.experiments.acceptance_record import parse_acceptance_record
    attempt = await run_attempt_v3(
        configured("B1"), environment(Adapter(), StubValidator()),
        InMemoryAttemptLogV3(), trace_limits=limits(), acceptance=binding(),
    )
    record = acceptance_record(attempt.record.run_id, attempt.record.incident_id, attempt.acceptance)
    doc = record.model_dump(mode="json")
    if mutation == "not_object":
        doc = []
    elif mutation == "no_context":
        doc["context"] = None
    elif mutation == "no_observation":
        doc["context"] = doc["result"] = None
        assert parse_acceptance_record(doc).restored().context is None
        return
    elif mutation == "policy":
        doc["context"]["handoff_decision_requested"] = "Different request"
    else:
        doc["result"]["basis"]["run_id"] = "different-run"
    with pytest.raises(ExperimentRecordError):
        parse_acceptance_record(doc)
