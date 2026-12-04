"""Continue after a checked missing-action reply while keeping its rejection."""
from __future__ import annotations
from typing import Final
from pydantic import ValidationError
from incident_platform.contracts.reply_check_codes import MISSING_PROPOSED_ACTION
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.output_with_source_findings import parse_observed_output
from saved_reply_checks import ResultKind
from verifier_response_rejection import classify_result as previous_classify

EXPECTED_STAGE: Final = "parse_final_response"
EXPECTED_ROLE: Final = "single_agent"
EXPECTED_ERROR_TYPE: Final = "StructuredOutputValidationError"
INVALID_OUTPUT: Final = "invalid_output"
CHECKED_REASON: Final = "native_model_output_rejected_missing_action"


def classify_result(result: dict, stopped: str | None, replies: list[dict]) -> tuple[str, str]:
    previous = previous_classify(result, stopped, replies)
    if previous != (ResultKind.STOP_REQUIRED, "error_outside_model_output_checks"):
        return previous
    if (stopped is not None or result.get("provider_errors")
            or result.get("execution_status") != INVALID_OUTPUT
            or result.get("failure_code") != MISSING_PROPOSED_ACTION
            or result.get("failure_class") != MISSING_PROPOSED_ACTION
            or result.get("native_validation_passed") is not None
            or result.get("candidate_accepted") is not False
            or result.get("acceptance_outcome") is not None
            or result.get("accepted_output") is not None
            or result.get("validation_violations") or result.get("acceptance_violations")
            or result.get("evidence_review_validation_errors")):
        return previous
    errors = result.get("runtime_errors", [])
    if len(errors) != 1:
        return previous
    error = errors[0]
    issues = error.get("violations", [])
    if (error.get("stage") != EXPECTED_STAGE or error.get("role_id") != EXPECTED_ROLE
            or error.get("exception_type") != EXPECTED_ERROR_TYPE or error.get("inference_error")
            or len(issues) != 1 or issues[0].get("code") != MISSING_PROPOSED_ACTION
            or issues[0].get("loc") != ["proposed_actions"]):
        return previous
    calls, usage = result.get("calls", []), result.get("usage", {})
    if (len(calls) != 1 or len(replies) != 1 or usage.get("llm_calls") != 1
            or usage.get("usage_available") is not True
            or usage.get("calls_with_unavailable_usage") != 0):
        return previous
    for key in ("input_tokens", "output_tokens"):
        value = replies[0].get("response", {}).get("usage", {}).get(key)
        native_usage = calls[0].get("result", {}).get("usage", {}).get(key, {})
        if (type(value) is not int or value < 0 or value != usage.get(key)
                or native_usage.get("availability") != "reported" or native_usage.get("value") != value):
            return previous
    try:
        request = InferenceRequest.model_validate(calls[0]["request"])
        response = InferenceResult.model_validate(calls[0]["result"])
        if (request.call_id != response.call_id or error.get("call_id") != response.call_id
                or request.context != response.context or request.model != response.requested_model
                or response.requested_model != response.resolved_model
                or request.model.model_id != replies[0]["request"]["model"]
                or [{"role":m.role,"content":m.content} for m in request.messages] != replies[0]["request"]["input"]):
            return previous
        document = strict_json_loads(response.completion_text)
        material = strict_json_loads(request.messages[1].content)["input"]
        if not isinstance(document, dict) or set(document) != {"output", "evidence_review"}:
            return previous
        candidate = document["output"]
        if (candidate != result.get("candidate_output")
                or candidate["basis"] != material["basis"]
                or candidate["basis"] != material["output_basis_template"]
                or any(candidate[k] != material[k] or candidate[k] != getattr(request.context,k)
                       for k in ("run_id", "incident_id"))):
            return previous
        parse_observed_output(candidate)
    except StructuredOutputValidationError as rejected:
        if [v.to_dict() for v in rejected.violations] == issues:
            return ResultKind.MODEL_OUTPUT_REJECTED, CHECKED_REASON
        return previous
    except (ValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return previous
    return previous
