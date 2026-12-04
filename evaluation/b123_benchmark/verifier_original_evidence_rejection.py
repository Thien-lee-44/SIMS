"""Read verifier claim evidence from its checked original records before replaying rejection."""
from __future__ import annotations
import json
from pydantic import TypeAdapter, ValidationError
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.output.check_source_claims import (
    ObservedCompactVerifierBasisEchoInput, parse_observed_verifier_result,
)
from incident_platform.output.check_source_read_proofs import ObservedVerificationClaim
from incident_platform.output.source_output_checks import ObservedVerifierValueError
from saved_reply_checks import ResultKind
from final_output_rejection import classify_result as original_classify
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.evidence.loader import parse_evidence
from incident_platform.output.check_source_claims import _copy_claim_evidence
from incident_platform.output.source_output_checks import _claim_material

VERIFIER_REJECTION = "verifier_rejection"
ALLOWED_REASONS = frozenset({"verifier_reference_scope_mismatch", "verifier-response-basis"})
CLAIMS = TypeAdapter(tuple[ObservedVerificationClaim, ...])


def read_original_claims(result: dict, request: InferenceRequest,
                         material: ObservedCompactVerifierBasisEchoInput,
                         replies: list[dict]):
    calls = result["calls"]
    if len(calls) < 2:
        raise ValueError("original_candidate_call_required")
    source_request = InferenceRequest.model_validate(calls[-2]["request"])
    if (source_request.context.run_id != request.context.run_id
            or source_request.context.incident_id != request.context.incident_id
            or [{"role":m.role,"content":m.content} for m in source_request.messages]
                != replies[-2]["request"]["input"]):
        raise ValueError("original_evidence_call_mismatch")
    source = strict_json_loads(source_request.messages[1].content)["input"]
    if (source["run_id"] != request.context.run_id or source["incident_id"] != request.context.incident_id
            or source["basis"] != material.candidate.basis.model_dump(mode="json")
            or result["candidate_output"] != material.candidate.model_dump(mode="json")):
        raise ValueError("original_evidence_scope_mismatch")
    records = {}
    for document in source["evidence"]:
        record = parse_evidence(document)
        identity = (record.schema_id, record.evidence_id)
        if identity in records:
            raise ValueError("duplicate_original_evidence")
        records[identity] = record
    original_bytes = material.claim_material.to_original_bytes()
    rows = strict_json_loads(original_bytes)
    for row in rows:
        checked = []
        for document in row["evidence"]:
            record = records[(document["schema_id"],document["evidence_id"])]
            if record.model_dump(mode="json") != document:
                raise ValueError("claim_evidence_differs_from_original")
            # The native helper keeps unset fields distinct from explicit nulls.
            checked.append(_copy_claim_evidence(record))
        row["evidence"] = checked
    claims = CLAIMS.validate_python(rows)
    if _claim_material(claims) != original_bytes:
        raise ValueError("rebuilt_claim_material_changed")
    return claims


def classify_result(result: dict, stopped: str | None, replies: list[dict]) -> tuple[str, str]:
    previous = original_classify(result, stopped, replies)
    if previous != (ResultKind.STOP_REQUIRED, "error_outside_model_output_checks"):
        return previous
    if (stopped is not None or result.get("provider_errors")
            or result.get("execution_status") != "failed"
            or result.get("failure_code") not in ALLOWED_REASONS
            or result.get("failure_class") != result.get("failure_code")
            or result.get("native_validation_passed") is not True
            or result.get("candidate_accepted") is not False
            or result.get("acceptance_outcome") != "failed"
            or result.get("accepted_output") is not None
            or result.get("validation_violations") or result.get("evidence_review_validation_errors")):
        return previous
    errors = result.get("runtime_errors", [])
    if len(errors) != 1:
        return previous
    error = errors[0]
    if (error.get("stage") != "parse_verifier_response"
            or error.get("exception_type") != "ObservedVerifierValueError"
            or error.get("role_id") != "verification"
            or len(error.get("violations", [])) != 1
            or error["violations"][0].get("code") != result.get("failure_code")
            or error.get("inference_error")):
        return previous
    acceptance = result.get("acceptance_violations", [])
    if len(acceptance) != 1 or acceptance[0].get("code") != "ACCEPTANCE_DEPENDENCY_FAILURE":
        return previous
    calls = result.get("calls", [])
    usage = result.get("usage", {})
    if (not calls or len(calls) != len(replies) or usage.get("usage_available") is not True
            or usage.get("calls_with_unavailable_usage") != 0 or usage.get("llm_calls") != len(calls)):
        return previous
    for key in ("input_tokens", "output_tokens"):
        values = [p.get("response", {}).get("usage", {}).get(key) for p in replies]
        if any(type(value) is not int or value < 0 for value in values) or sum(values) != usage.get(key):
            return previous
    native_call = calls[-1]
    if error.get("call_id") != native_call.get("result", {}).get("call_id"):
        return previous
    try:
        request = InferenceRequest.model_validate(native_call["request"])
        response = InferenceResult.model_validate(native_call["result"])
        if [{"role": m.role, "content": m.content} for m in request.messages] != replies[-1]["request"]["input"]:
            return previous
        material = ObservedCompactVerifierBasisEchoInput.model_validate_json(request.messages[1].content)
        claims = read_original_claims(result, request, material, replies)
        # This pure native parser verifies input, model, settings and basis before checking citations.
        parse_observed_verifier_result(request, response, claims)
    except ObservedVerifierValueError as error:
        if error.reason == result.get("failure_code") and error.reason in ALLOWED_REASONS:
            return VERIFIER_REJECTION, "native_verifier_rejected_completed_model_" + error.reason
        return previous
    except (ArtifactRejectedError, ValidationError, ValueError, TypeError, KeyError, IndexError):
        return previous
    return previous
