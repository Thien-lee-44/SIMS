"""Classify saved final-output rejections by replaying the unchanged native parser."""
from __future__ import annotations
from typing import Final
from pydantic import TypeAdapter, ValidationError
from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.roles import ROLE_SET, role_definition
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.reference_output import CommonBasis
from incident_platform.output.output_with_source_findings import parse_observed_output
from incident_platform.state.binding import verify_state_binding
from b123.runtime import EvidenceReview
from saved_reply_checks import ResultKind, SOURCE_ERROR_CODES
from verifier_response_rejection import classify_result as previous_classify

FINAL_PARSE_STAGE: Final = "parse_final_response"
SINGLE_ROLE: Final = "single_agent"
OUTPUT_ERROR_TYPE: Final = "StructuredOutputValidationError"
INVALID_OUTPUT: Final = "invalid_output"
CHECKED_REASON: Final = "native_parser_reproduced_saved_output_rejection"
BASIS = TypeAdapter(CommonBasis)


def classify_result(result: dict, stopped: str | None, replies: list[dict]) -> tuple[str, str]:
    previous = previous_classify(result, stopped, replies)
    if previous != (ResultKind.STOP_REQUIRED, "error_outside_model_output_checks"):
        return previous
    if (stopped is not None or result.get("provider_errors")
            or result.get("execution_status") != INVALID_OUTPUT
            or result.get("native_validation_passed") is not None
            or result.get("candidate_accepted") is not False
            or result.get("acceptance_outcome") is not None or result.get("accepted_output") is not None
            or result.get("validation_violations") or result.get("acceptance_violations")
            or result.get("evidence_review_validation_errors")):
        return previous
    errors = result.get("runtime_errors", [])
    if len(errors) != 1:
        return previous
    error = errors[0]
    issues = error.get("violations", [])
    role = error.get("role_id")
    if (error.get("stage") != FINAL_PARSE_STAGE or role not in {SINGLE_ROLE, ROLE_PLANNING}
            or error.get("exception_type") != OUTPUT_ERROR_TYPE or error.get("inference_error")
            or not issues or result.get("failure_code") != issues[0].get("code")
            or result.get("failure_class") != result.get("failure_code")
            or any(v.get("code") in SOURCE_ERROR_CODES for v in issues)):
        return previous
    calls, usage = result.get("calls", []), result.get("usage", {})
    stages = result.get("stages", [])
    if (not calls or len(calls) != len(replies) or usage.get("llm_calls") != len(calls)
            or usage.get("usage_available") is not True or usage.get("calls_with_unavailable_usage") != 0
            or not stages or any(s.get("status") != "completed" for s in stages[:-1])
            or stages[-1].get("status") != "failed" or stages[-1].get("failure_stage") != FINAL_PARSE_STAGE
            or stages[-1].get("role_id") != role
            or [identity for stage in stages for identity in stage.get("calls", [])]
                != [c.get("result", {}).get("call_id") for c in calls]):
        return previous
    expected_roles = ([definition.role_id for definition in ROLE_SET if definition.role_id != ROLE_VERIFICATION]
                      if role == ROLE_PLANNING else [SINGLE_ROLE])
    if ([stage.get("role_id") for stage in stages] != expected_roles
            or any(not stage.get("calls") or len(stage["calls"]) > (2 if stage["role_id"] == ROLE_PLANNING else 1)
                   for stage in stages)):
        return previous
    expected_call_roles = [None if stage["role_id"] == SINGLE_ROLE else stage["role_id"]
                           for stage in stages for _ in stage["calls"]]
    if [call.get("request", {}).get("context", {}).get("role") for call in calls] != expected_call_roles:
        return previous
    for key in ("input_tokens", "output_tokens"):
        values = [p.get("response", {}).get("usage", {}).get(key) for p in replies]
        if any(type(v) is not int or v < 0 for v in values) or sum(values) != usage.get(key):
            return previous
        for call, value in zip(calls, values, strict=True):
            recorded = call.get("result", {}).get("usage", {}).get(key, {})
            if recorded.get("availability") != "reported" or recorded.get("value") != value:
                return previous
    try:
        for call, reply in zip(calls, replies, strict=True):
            request = InferenceRequest.model_validate(call["request"])
            response = InferenceResult.model_validate(call["result"])
            if (request.call_id != response.call_id or request.context != response.context
                    or request.model != response.requested_model or response.requested_model != response.resolved_model
                    or request.model.model_id != reply["request"]["model"]
                    or [{"role":m.role,"content":m.content} for m in request.messages] != reply["request"]["input"]):
                return previous
        if (error.get("call_id") != response.call_id
                or request.context.role != (ROLE_PLANNING if role == ROLE_PLANNING else None)):
            return previous
        document = strict_json_loads(response.completion_text)
        material = strict_json_loads(request.messages[1].content)["input"]
        if role == ROLE_PLANNING:
            if not isinstance(document, dict) or set(document) != {"response"}:
                return previous
            document = document["response"]
            if material.get("role_id") != ROLE_PLANNING:
                return previous
        if not isinstance(document, dict) or set(document) != {"output", "evidence_review"}:
            return previous
        review = EvidenceReview.model_validate(document["evidence_review"])
        visible = {row["evidence_id"] for row in material["evidence"]}
        if any(identity not in visible for c in review.conflicts for identity in (*c.evidence_ids_a,*c.evidence_ids_b)):
            return previous
        candidate = document["output"]
        if (not isinstance(candidate, dict) or candidate != result.get("candidate_output")
                or candidate["basis"] != material["basis"] or candidate["basis"] != material["output_basis_template"]
                or any(candidate[k] != material[k] or candidate[k] != getattr(request.context,k)
                       for k in ("run_id", "incident_id"))):
            return previous
        BASIS.validate_python(material["basis"])
        if role == ROLE_PLANNING or candidate["basis"].get("kind") == "state":
            saved_state = result["final_state"]
            binding = verify_state_binding(candidate["basis"]["state"], saved_state)
            if role == ROLE_PLANNING:
                expected_state = {field: saved_state[field] for field in role_definition(ROLE_PLANNING).state_fields}
                if material["role_basis_template"] != binding.model_dump(mode="json"):
                    return previous
            else:
                expected_state = saved_state
            if material["state"] != expected_state:
                return previous
        elif "state" in material or result.get("final_state") is not None:
            return previous
        # Only this pure output parser can authorize continuation. No other exception does.
        try:
            parse_observed_output(candidate)
        except StructuredOutputValidationError as rejected:
            if [v.to_dict() for v in rejected.violations] == issues:
                return ResultKind.MODEL_OUTPUT_REJECTED, CHECKED_REASON
    except (ArtifactRejectedError, ValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return previous
    return previous
