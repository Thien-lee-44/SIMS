"""Check saved output reviews for B1 and B2 with test replies."""

import json

import pytest
from test_output_acceptance_with_run_settings import Adapter, binding, configured, limits
from test_raw_evidence_runs import StubValidator, environment

from incident_platform.contracts.baselines import B1, B2
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.storage.run_records import ExperimentRecordError
from incident_platform.output.acceptance_record import (
    acceptance_record,
    load_acceptance_record,
)


@pytest.mark.parametrize("flag", [B1, B2])
@pytest.mark.parametrize("invalid", [False, True])
async def test_saved_output_review_loads_and_rejects_wrong_fields(flag: str, invalid: bool) -> None:
    attempt = await run_paired_attempt(
        configured(flag), environment(Adapter(invalid=invalid), StubValidator()),
        PairedAttemptLog(), trace_limits=limits(), acceptance=binding(),
    )
    assert attempt.acceptance is not None
    record = acceptance_record(
        attempt.record.run_id, attempt.record.incident_id, attempt.acceptance,
    )
    restored = load_acceptance_record(record.model_dump_json())
    assert restored.restored() == attempt.acceptance
    assert restored.context is not None
    assert restored.context.basis.kind == ("raw_evidence" if flag == B1 else "state")
    doc = record.model_dump(mode="json")
    with pytest.raises(ExperimentRecordError) as error:
        load_acceptance_record(json.dumps({**doc, "unexpected_field": True}))
    assert len(error.value.violations) == 1
    assert error.value.violations[0].loc == ("unexpected_field",)
    assert error.value.violations[0].code == "extra_forbidden"

    doc["run_id"] = "different-run"
    with pytest.raises(ExperimentRecordError) as error:
        load_acceptance_record(json.dumps(doc))
    assert len(error.value.violations) == 1
    assert "The context belongs to a different run or incident." in error.value.violations[0].message


@pytest.mark.parametrize("mutation", ["not_object", "no_context", "no_observation", "policy", "basis"])
async def test_companion_rejects_inconsistent_scope_or_keeps_unstarted(mutation: str) -> None:
    from incident_platform.output.acceptance_record import parse_acceptance_record
    attempt = await run_paired_attempt(
        configured(B1), environment(Adapter(), StubValidator()),
        PairedAttemptLog(), trace_limits=limits(), acceptance=binding(),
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
