"""Exact trace8 lifecycle registration; synthetic captures are not campaign evidence."""

import rfc8785
import pytest
from test_action_trace_runtime import begin, finish
from test_inference_port import fixed_clock, fixed_monotonic
from trace_fixtures import trace_doc

from incident_platform.tracing.model import TraceRecordV2, TraceRecordV6, TraceRecordV7, TraceRecordV8
from incident_platform.tracing.observed_io import load_observed_trace
from incident_platform.tracing.session import TraceSession


def observed_trace():
    document = trace_doc(sealed=False)
    document["schema_version"] = "8.0.0"
    document["config"] = {
        "schema_id": "experiment_config", "schema_version": "8.0.0", "config_id": "synthetic-observed",
        "config_hash": {"status": "computed", "value": "8" * 64, "hash_algorithm": "sha-256",
                        "canonicalization_id": "plan04-jcs-rfc8785-v1",
                        "projection_id": "experiment-config-observed-r1"},
    }
    return TraceRecordV8.model_validate(document)


def test_original_action_lifecycle_retains_exact_trace8_after_seal():
    moments, ticks = fixed_clock(), fixed_monotonic()
    identities = iter(("observed-start", "observed-finish", "observed-next"))
    session = TraceSession(observed_trace(), new_id=lambda: next(identities),
                           clock=lambda: next(moments), monotonic=lambda: next(ticks))
    handle = begin(session)
    finish(session, handle)
    session.seal()
    captured = session.snapshot()
    assert isinstance(captured, TraceRecordV8)
    assert captured.capture_status == "sealed"
    assert len(captured.events) == 2
    assert load_observed_trace(rfc8785.dumps(captured.model_dump(mode="json"))) == captured


@pytest.mark.parametrize("old_reader", (TraceRecordV2, TraceRecordV6, TraceRecordV7))
def test_legacy_trace_readers_do_not_admit_observed_config8(old_reader):
    with pytest.raises(ValueError):
        old_reader.model_validate(observed_trace().model_dump(mode="json"))


def test_observed_reader_does_not_upgrade_an_original_trace2():
    with pytest.raises(ValueError):
        load_observed_trace(rfc8785.dumps(trace_doc(sealed=False)))
