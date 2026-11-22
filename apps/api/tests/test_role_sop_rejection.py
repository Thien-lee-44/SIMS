"""A refused SOP applicability proposal is a failed attempt, not an accepted action."""
from types import SimpleNamespace

import pytest

from incident_platform.contracts.errors import ContractViolation
from incident_platform.experiments import role_sop_rejection as subject
from incident_platform.sop.evaluation import SopEvaluationValidationError


def rejection(code="SOP_RESULT_MISMATCH", location=("delta", "changes", 0)):
    return SopEvaluationValidationError((ContractViolation(code, location, "invalid original proposal"),))


def history(*, status="completed", text="{}", tools=(), consumed=None, proposals=(object(),)):
    response = SimpleNamespace(status=status, completion_text=text, tool_requests=tools)
    return SimpleNamespace(result=SimpleNamespace(result=response), reservation=object(),
                           admissions=(object(),), consumption=consumed, acceptance=None,
                           tool_reserved=None, response=lambda: SimpleNamespace(proposals=proposals))


def test_exact_original_sop_proposal_mismatch_is_failed_not_accepted(monkeypatch):
    monkeypatch.setattr(subject, "call_capture_complete", lambda reserved, result: True)
    assert subject.model_sop_delta_rejection(history(), rejection())


@pytest.mark.parametrize("error", [
    rejection("INPUT_IDENTITY_MISMATCH", ("evaluation",)),
    rejection("SOP_RESULT_MISMATCH", ("source", 0)),
    rejection("SOP_RESULT_MISMATCH", ("delta", "changes", 0, "unexpected")),
    rejection("SOP_RESULT_MISMATCH", ("delta", "changes", -1)),
    ValueError("not a source proposal mismatch"),
])
def test_source_or_other_errors_still_propagate(monkeypatch, error):
    monkeypatch.setattr(subject, "call_capture_complete", lambda reserved, result: True)
    assert not subject.model_sop_delta_rejection(history(), error)


@pytest.mark.parametrize("changes", [
    {"status": "provider_error"}, {"text": None}, {"tools": (object(),)},
    {"consumed": object()}, {"proposals": ()},
])
def test_no_unsettled_or_unverified_capture_classification(monkeypatch, changes):
    monkeypatch.setattr(subject, "call_capture_complete", lambda reserved, result: True)
    assert not subject.model_sop_delta_rejection(history(**changes), rejection())


def test_capture_must_match_original_reserved_call(monkeypatch):
    monkeypatch.setattr(subject, "call_capture_complete", lambda reserved, result: False)
    assert not subject.model_sop_delta_rejection(history(), rejection())


def test_unparseable_original_response_is_not_classified(monkeypatch):
    monkeypatch.setattr(subject, "call_capture_complete", lambda reserved, result: True)
    value = history()
    value.response = lambda: (_ for _ in ()).throw(ValueError("invalid"))
    assert not subject.model_sop_delta_rejection(value, rejection())


def test_rejected_b3_role_trace_closes_as_rejected_not_succeeded():
    from unittest.mock import Mock
    from incident_platform.experiments.benchmark_roles import BenchmarkRoleProducer
    from incident_platform.tracing.model import RoleResult

    producer = object.__new__(BenchmarkRoleProducer)
    producer._role_action = object()
    producer._trace = Mock()
    producer.reject_invalid_role_action()
    assert producer._role_action is None
    assert producer._trace.finish.call_count == 1
    assert producer._trace.finish.call_args.kwargs["status"] == "rejected"
    assert isinstance(producer._trace.finish.call_args.kwargs["result"], RoleResult)
