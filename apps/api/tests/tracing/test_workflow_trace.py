"""Check that each trace reader enforces its record format."""

import pytest
import rfc8785
from test_action_trace_runtime import begin, finish
from test_inference_port import fixed_clock, fixed_monotonic
from trace_test_data import trace_doc

from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.model import (
    BasicRunTrace,
    CampaignTrace,
    ModelBenchmarkTrace,
)
from incident_platform.tracing.session import TraceSession
from incident_platform.tracing.source_run_trace_reader import load_observed_trace


def observed_trace():
    document = trace_doc(sealed=False)
    document["schema_id"] = "comparison_trace"
    document["config"] = {
        "config_id": "comparison_settings",
        "config_hash": {"status": "computed", "value": "8" * 64, "hash_algorithm": "sha-256",
                        "json_format": "rfc8785",
                        "hash_fields": "comparison-run-settings"},
    }
    return CampaignTrace.model_validate(document)


def test_finished_trace_keeps_both_actions_and_reads_back_exactly():
    moments, ticks = fixed_clock(), fixed_monotonic()
    identities = iter(("observed-start", "observed-finish", "observed-next"))
    session = TraceSession(observed_trace(), new_id=lambda: next(identities),
                           clock=lambda: next(moments), monotonic=lambda: next(ticks))
    handle = begin(session)
    finish(session, handle)
    session.seal()
    trace = session.read_trace()
    assert isinstance(trace, CampaignTrace)
    assert trace.trace_status == "sealed"
    assert len(trace.events) == 2
    document = trace.model_dump(mode="json")
    assert "schema_version" not in document
    assert load_observed_trace(rfc8785.dumps(document)) == trace
    with pytest.raises(TraceValidationError):
        load_observed_trace(rfc8785.dumps(document | {"schema_version": "unexpected_format"}))


@pytest.mark.parametrize(("reader", "code"), (
    (BasicRunTrace, "UNKNOWN_SCHEMA_ID"),
    (ModelBenchmarkTrace, "UNKNOWN_SCHEMA_ID"),
))
def test_other_trace_readers_reject_comparison_trace(reader, code):
    with pytest.raises(TraceValidationError, match=code):
        reader.model_validate(observed_trace().model_dump(mode="json"))


def test_current_trace_reader_rejects_an_earlier_trace():
    with pytest.raises(TraceValidationError, match="UNKNOWN_SCHEMA_ID"):
        load_observed_trace(rfc8785.dumps(trace_doc(sealed=False)))
