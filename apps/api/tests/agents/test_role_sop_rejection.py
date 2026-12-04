"""A refused SOP applicability proposal is a failed attempt, not an accepted action."""
from types import SimpleNamespace

import pytest

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.procedure_check_codes import SOP_RESULT_MISMATCH
from incident_platform.experiments.runs import report_sop_rejection as subject
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.sop.evaluation import SopEvaluationValidationError


def rejection(code=SOP_RESULT_MISMATCH, location=("delta", "changes", 0)):
    return SopEvaluationValidationError((ContractViolation(code, location, "invalid original proposal"),))


def history(*, status=CALL_COMPLETED, text="{}", tools=(), consumed=None, proposals=(object(),)):
    response = SimpleNamespace(status=status, completion_text=text, tool_requests=tools)
    return SimpleNamespace(result=SimpleNamespace(result=response), reservation=object(),
                           admissions=(object(),), consumption=consumed, acceptance=None,
                           tool_reserved=None, response=lambda: SimpleNamespace(proposals=proposals))


def test_exact_original_sop_proposal_mismatch_is_failed_not_accepted(monkeypatch):
    monkeypatch.setattr(subject, "call_record_complete", lambda reserved, result: True)
    assert subject.model_sop_delta_rejection(history(), rejection())


@pytest.mark.parametrize("error", [
    rejection("INPUT_IDENTITY_MISMATCH", ("evaluation",)),
    rejection(SOP_RESULT_MISMATCH, ("source", 0)),
    rejection(SOP_RESULT_MISMATCH, ("delta", "changes", 0, "unexpected")),
    rejection(SOP_RESULT_MISMATCH, ("delta", "changes", -1)),
    ValueError("not a source proposal mismatch"),
])
def test_source_or_other_errors_still_propagate(monkeypatch, error):
    monkeypatch.setattr(subject, "call_record_complete", lambda reserved, result: True)
    assert not subject.model_sop_delta_rejection(history(), error)


@pytest.mark.parametrize("changes", [
    {"status": "provider_error"}, {"text": None}, {"tools": (object(),)},
    {"consumed": object()}, {"proposals": ()},
])
def test_unconfirmed_or_unchecked_model_results_do_not_classify_the_rejection(monkeypatch, changes):
    monkeypatch.setattr(subject, "call_record_complete", lambda reserved, result: True)
    assert not subject.model_sop_delta_rejection(history(**changes), rejection())


def test_model_result_must_match_the_reserved_call(monkeypatch):
    monkeypatch.setattr(subject, "call_record_complete", lambda reserved, result: False)
    assert not subject.model_sop_delta_rejection(history(), rejection())


def test_unparseable_original_response_is_not_classified(monkeypatch):
    monkeypatch.setattr(subject, "call_record_complete", lambda reserved, result: True)
    value = history()
    value.response = lambda: (_ for _ in ()).throw(ValueError("invalid"))
    assert not subject.model_sop_delta_rejection(value, rejection())
