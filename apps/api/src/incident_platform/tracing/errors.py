"""Closed, content-free rejection and diagnostic locations (ADR 0015)."""

from collections.abc import Iterable
from typing import Literal

from pydantic import ValidationError

from incident_platform.contracts.envelope import SCHEMA_VERSION_PATTERN, EnvelopeErrorCode
from incident_platform.contracts.errors import ArtifactRejectedError, violations_from_pydantic
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER, STRICT_JSON_ERROR_CODES

# Registered literal fields only; never extend this registry from submitted keys.
REGISTERED_FIELD_TOKENS = frozenset(
    [
        "schema_id",
        "schema_version",
        "run_id",
        "trace_id",
        "incident_id",
        "config_id",
        "config",
        "config_hash",
        "status",
        "value",
        "reason",
        "hash_algorithm",
        "canonicalization_id",
        "projection_id",
        "retry_of_run_id",
        "capture_status",
        "limits",
        "events",
        "event_id",
        "sequence",
        "action_id",
        "parent_action_id",
        "retry_of_action_id",
        "actor",
        "kind",
        "agent_id",
        "role",
        "role_id",
        "role_version",
        "component_id",
        "basis",
        "state",
        "state_version",
        "state_hash",
        "input",
        "input_id",
        "representation",
        "reference",
        "phase",
        "recorded_at",
        "details",
        "operation",
        "observation",
        "tool",
        "source_links",
        "duration_ms",
        "result",
        "diagnostics",
        "location",
        "name",
        "exception_kind",
        "code",
        "index",
        "request",
        "call_id",
        "model",
        "provider",
        "model_id",
        "revision",
        "revision_status",
        "prompt",
        "prompt_id",
        "prompt_version",
        "settings_version",
        "allowed_tools",
        "version",
        "input_contract",
        "output_contract",
        "arguments",
        "requesting_call_id",
        "request_ordinal",
        "policy",
        "allowlist_id",
        "allowlist_version",
        "permission_policy_id",
        "permission_policy_version",
        "delta",
        "delta_id",
        "transition_rules_version",
        "validator_id",
        "validator_version",
        "verifier_id",
        "verifier_version",
        "candidate",
        "decision_id",
        "policy_id",
        "policy_version",
        "result_input",
        "inference",
        "request_observation",
        "requested_model",
        "resolved_model",
        "effective_settings",
        "adapter_invoked",
        "usage",
        "error_code",
        "requested",
        "effective",
        "temperature",
        "top_p",
        "max_output_tokens",
        "seed",
        "input_tokens",
        "output_tokens",
        "provider_latency_ms",
        "availability",
        "handler_invoked",
        "output",
        "after",
        "commitment",
        "receipt_id",
        "verdict",
        "finding_action_ids",
        "decision",
        "reason_codes",
        "related_action_ids",
        "disposition",
        "terminal_status",
        "acceptance_action_id",
        "validation_action_id",
        "verification_action_id",
        "max_actions",
        "max_events",
        "max_total_bytes",
        "max_event_bytes",
        "max_diagnostics_per_action",
        "max_source_links_per_action",
        "max_parent_depth",
        "artifact_hash",
        "sop_id",
        "sop_data_version",
        "dt_snapshot_id",
        "dt_snapshot_version",
        "context_id",
        "evidence_id",
        "state_version_before",
        "state_version_after",
        "messages",
        "content",
        "timeout_ms",
        "settings",
        "error",
        "error_type",
        "provider_code",
        "retryable",
        "timing",
        "started_at",
        "finished_at",
        "completion_text",
        "tool_requests",
        "arguments_json",
        "finish_reason",
    ]
)
TRACE_ERROR_CODES = (
    frozenset(
        [
            "TRACE_SCOPE_MISMATCH",
            "TRACE_SEQUENCE_INVALID",
            "TRACE_DUPLICATE_EVENT",
            "TRACE_ACTION_LIFECYCLE_INVALID",
            "TRACE_PARENT_INVALID",
            "TRACE_RETRY_INVALID",
            "TRACE_CONTEXT_CHANGED",
            "TRACE_SOURCE_LINK_INVALID",
            "TRACE_RESULT_MISMATCH",
            "TRACE_INPUT_UNRESOLVED",
            "TRACE_CLOCK_INVALID",
            "TRACE_LIMIT_EXCEEDED",
            "TRACE_UNFINISHED_ACTION",
            "TRACE_RECONCILIATION_MISMATCH",
        ]
    )
    | STRICT_JSON_ERROR_CODES
    | frozenset(code.value for code in EnvelopeErrorCode)
)

LocationPart = (
    tuple[Literal["field"], str] | tuple[Literal["index"], int] | tuple[Literal["unrecognized"]]
)


def normalize_location(location: Iterable[object]) -> tuple[LocationPart, ...]:
    """Discard unregistered field names, discriminator values and malformed indices."""
    result: list[LocationPart] = []
    for part in location:
        if isinstance(part, str) and part in REGISTERED_FIELD_TOKENS:
            result.append(("field", part))
        elif type(part) is int and 0 <= part <= MAX_SAFE_INTEGER:
            result.append(("index", part))
        else:
            result.append(("unrecognized",))
    return tuple(result)


class TraceValidationError(ArtifactRejectedError):
    """One safe rejection; original input, keys, messages and values are not retained."""

    def __init__(self, code: str, location: Iterable[object] = ()) -> None:
        self.code = code if code in TRACE_ERROR_CODES else "TRACE_RESULT_MISMATCH"
        self.location = normalize_location(location)
        super().__init__(self.code)

    def to_dict(self) -> dict[str, object]:
        location: list[dict[str, object]] = []
        for part in self.location:
            token: dict[str, object] = {"kind": part[0]}
            if part[0] == "field":
                token["name"] = part[1]
            elif part[0] == "index":
                token["value"] = part[1]
            location.append(token)
        return {"code": self.code, "location": location}


def pydantic_rejection(error: ValidationError) -> TraceValidationError:
    # Do not expose Pydantic input/context/message text or unregistered locations.
    violation = violations_from_pydantic(error, max_violations=1)[0]
    code = violation.code
    if code in TRACE_ERROR_CODES:
        return TraceValidationError(code, violation.loc)
    if code == "INVALID_TIMESTAMP":
        code = "TRACE_CLOCK_INVALID"
    elif violation.loc and violation.loc[-1] == "schema_id":
        code = "UNKNOWN_SCHEMA_ID"
    elif violation.loc and violation.loc[-1] == "schema_version":
        received = error.errors(include_url=False)[0].get("input")
        if code == "missing":
            code = "MISSING_SCHEMA_VERSION"
        elif not isinstance(received, str) or SCHEMA_VERSION_PATTERN.fullmatch(received) is None:
            code = "INVALID_SCHEMA_VERSION"
        else:
            code = "UNSUPPORTED_SCHEMA_VERSION"
    return TraceValidationError(code, violation.loc)
