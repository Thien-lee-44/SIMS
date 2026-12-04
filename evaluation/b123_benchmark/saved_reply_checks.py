"""Classify saved replies before continuing the study."""
from __future__ import annotations

from enum import StrEnum

from b123.common import digest

EXPECTED_OUTPUT_TOKEN_LIMIT = 8192
MODEL_OUTPUT_STAGES = frozenset({"parse_final_response", "parse_role_response", "check_role_binding",
    "apply_state_proposal", "parse_verifier_response", "validate_output", "verify_claims"})
MODEL_ERROR_TYPES = frozenset({"ArtifactRejectedError", "ValidationError", "RuntimeFailure", "StateTransitionError"})
MODEL_STATE_REJECTION_CODES = frozenset({"UNRESOLVED_DELTA_REFERENCE"})
SOURCE_ERROR_CODES = frozenset({"EVIDENCE_SCOPE_MISMATCH", "SOURCE_READ_SCOPE_MISMATCH",
    "SOURCE_READ_NOT_DELIVERED", "DT_BASIS_MISMATCH", "SOP_BASIS_MISMATCH",
    "UNDELIVERED_DT_REFERENCE", "SOP_SOURCE_UNAVAILABLE", "SOP_SOURCE_MISMATCH",
    "ACCEPTANCE_DEPENDENCY_FAILURE"})

class ResultKind(StrEnum):
    COMPLETED = "completed"
    MODEL_OUTPUT_REJECTED = "model_output_rejected"
    OUTPUT_LIMIT = "output_limit"
    STOP_REQUIRED = "stop_required"


def classify_result(result: dict, stopped: str | None, replies: list[dict]) -> tuple[ResultKind, str]:
    if stopped is not None or result.get("provider_errors"):
        return ResultKind.STOP_REQUIRED, "provider_or_budget_stop"
    calls = result.get("calls", [])
    if not calls or len(calls) != len(replies):
        return ResultKind.STOP_REQUIRED, "unconfirmed_call_count"
    output_limit = False
    for index, (call, reply) in enumerate(zip(calls, replies, strict=True)):
        native = call.get("result", {})
        response = reply.get("response", {})
        if (reply.get("http_status") != 200 or not response.get("id")
                or response.get("error") or not reply.get("finished_at")
                or reply.get("failure") or reply.get("payload_hash") != digest(reply.get("request"))):
            return ResultKind.STOP_REQUIRED, "incomplete_provider_response"
        if response.get("status") == "incomplete":
            expected_limit = reply.get("request", {}).get("max_output_tokens")
            usage = response.get("usage", {})
            if (index != len(calls)-1 or response.get("incomplete_details") != {"reason": "max_output_tokens"}
                    or type(expected_limit) is not int or expected_limit != EXPECTED_OUTPUT_TOKEN_LIMIT
                    or usage.get("output_tokens") != expected_limit
                    or native.get("usage", {}).get("output_tokens", {}).get("value") != expected_limit
                    or native.get("usage", {}).get("input_tokens", {}).get("value") != usage.get("input_tokens")
                    or native.get("status") != "rejected"
                    or native.get("error", {}).get("provider_code") != "incomplete_max_output_tokens"):
                return ResultKind.STOP_REQUIRED, "unclassified_incomplete_response"
            output_limit = True
            continue
        if (native.get("status") != "completed" or response.get("status") != "completed"
                or response.get("incomplete_details") or native.get("error")):
            return ResultKind.STOP_REQUIRED, "incomplete_provider_response"
        saved_text = "".join(content["text"] for item in response.get("output", [])
                            for content in item.get("content", []) if content.get("type") == "output_text")
        if saved_text != native.get("completion_text"):
            return ResultKind.STOP_REQUIRED, "saved_response_differs_from_native_call"
    if output_limit:
        errors = result.get("runtime_errors", [])
        known_codes = {"incomplete_max_output_tokens", "verifier-call-scope"}
        if (result.get("execution_status") != "provider_error"
                or result.get("failure_code") != "incomplete_max_output_tokens"
                or result.get("candidate_accepted") or result.get("accepted_output") is not None
                or any(error.get("stage") not in {"model_request", "parse_verifier_response"}
                       or not error.get("violations")
                       or any(v.get("code") not in known_codes for v in error["violations"]) for error in errors)
                or any(v.get("code") != "ACCEPTANCE_DEPENDENCY_FAILURE"
                       for v in result.get("acceptance_violations", []))):
            return ResultKind.STOP_REQUIRED, "output_limit_with_unclassified_failure"
        return ResultKind.OUTPUT_LIMIT, "reported_output_token_limit_no_retry"
    errors = result.get("runtime_errors", [])
    for error in errors:
        if error.get("exception_type") == "StateTransitionError" and (
                error.get("stage") != "apply_state_proposal"
                or any(v.get("code") not in MODEL_STATE_REJECTION_CODES for v in error.get("violations", []))):
            return ResultKind.STOP_REQUIRED, "unclassified_state_transition_failure"
        if (error.get("stage") not in MODEL_OUTPUT_STAGES
                or error.get("exception_type") not in MODEL_ERROR_TYPES
                or not error.get("violations") or error.get("inference_error")):
            return ResultKind.STOP_REQUIRED, "error_outside_model_output_checks"
    issues = [*result.get("validation_violations", []), *result.get("acceptance_violations", [])]
    issues.extend(v for error in errors for v in error.get("violations", []))
    if any(issue.get("code") in SOURCE_ERROR_CODES
           or issue.get("message") == "independent source verification failed" for issue in issues):
        return ResultKind.STOP_REQUIRED, "source_or_state_integrity_failure"
    if result.get("execution_status") == "completed" and not errors:
        return ResultKind.COMPLETED, "workflow_completed"
    if result.get("execution_status") == "invalid_output" and (issues or result.get("evidence_review_validation_errors")):
        return ResultKind.MODEL_OUTPUT_REJECTED, "native_model_output_rejection"
    return ResultKind.STOP_REQUIRED, "unclassified_failure"
