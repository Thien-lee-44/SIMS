"""Report trace errors using approved codes and field paths."""

from collections.abc import Iterable
from typing import Final, Literal

from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeErrorCode
from incident_platform.contracts.errors import (
    INVALID_TIMESTAMP,
    ArtifactRejectedError,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER, STRICT_JSON_ERROR_CODES

# Registered literal fields only; never extend this registry from submitted keys.
REGISTERED_FIELD_TOKENS = frozenset(
    [
        "schema_id",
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
        "json_format",
        "hash_fields",
        "retry_of_run_id",
        "trace_status",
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
        "issues",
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
        "instruction_set",
        "settings_id",
        "allowed_tools",
        "source_kind",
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
        "change_rule",
        "validator_id",
        "validator_settings_hash",
        "verifier_id",
        "verifier_version",
        "candidate",
        "decision_id",
        "policy_id",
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
        "decision_status",
        "acceptance_action_id",
        "validation_action_id",
        "verification_action_id",
        "max_actions",
        "max_events",
        "max_total_bytes",
        "max_event_bytes",
        "max_issues_per_action",
        "max_source_links_per_action",
        "max_parent_depth",
        "artifact_hash",
        "sop_id",
        "step_set",
        "map_id",
        "map_revision",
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
ACTION_CANCELLED_CODE: Final = "CANCELLED"
ACTION_TIMEOUT_CODE: Final = "TIMEOUT"


TRACE_SCHEMA_UNKNOWN: Final = "UNKNOWN_SCHEMA_ID"
ACTION_VALIDATION_FAILED: Final = "VALIDATION_FAILED"


TRACE_SCOPE_MISMATCH: Final = "TRACE_SCOPE_MISMATCH"
TRACE_SEQUENCE_INVALID: Final = "TRACE_SEQUENCE_INVALID"
TRACE_DUPLICATE_EVENT: Final = "TRACE_DUPLICATE_EVENT"
TRACE_ACTION_LIFECYCLE_INVALID: Final = "TRACE_ACTION_LIFECYCLE_INVALID"
TRACE_PARENT_INVALID: Final = "TRACE_PARENT_INVALID"
TRACE_RETRY_INVALID: Final = "TRACE_RETRY_INVALID"
TRACE_CONTEXT_CHANGED: Final = "TRACE_CONTEXT_CHANGED"
TRACE_SOURCE_LINK_INVALID: Final = "TRACE_SOURCE_LINK_INVALID"
TRACE_RESULT_MISMATCH: Final = "TRACE_RESULT_MISMATCH"
TRACE_CLOCK_INVALID: Final = "TRACE_CLOCK_INVALID"
TRACE_LIMIT_EXCEEDED: Final = "TRACE_LIMIT_EXCEEDED"
TRACE_UNFINISHED_ACTION: Final = "TRACE_UNFINISHED_ACTION"
TRACE_CALL_MISMATCH: Final = "TRACE_CALL_MISMATCH"
OPERATION_ERROR: Final = "OPERATION_ERROR"
POLICY_REJECTED: Final = "POLICY_REJECTED"
INVALID_RESULT: Final = "INVALID_RESULT"
STATE_TRANSITION_REJECTED: Final = "STATE_TRANSITION_REJECTED"
UNREGISTERED_OPERATION: Final = "UNREGISTERED_OPERATION"
DISALLOWED_OPERATION: Final = "DISALLOWED_OPERATION"
INVALID_ARGUMENTS: Final = "INVALID_ARGUMENTS"
PERMISSION_DENIED: Final = "PERMISSION_DENIED"


TRACE_ERROR_CODES = (
    frozenset(
        [
            TRACE_SCOPE_MISMATCH,
            TRACE_SEQUENCE_INVALID,
            TRACE_DUPLICATE_EVENT,
            TRACE_ACTION_LIFECYCLE_INVALID,
            TRACE_PARENT_INVALID,
            TRACE_RETRY_INVALID,
            TRACE_CONTEXT_CHANGED,
            TRACE_SOURCE_LINK_INVALID,
            TRACE_RESULT_MISMATCH,
            "TRACE_INPUT_UNRESOLVED",
            TRACE_CLOCK_INVALID,
            TRACE_LIMIT_EXCEEDED,
            TRACE_UNFINISHED_ACTION,
            TRACE_CALL_MISMATCH,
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
    """One safe rejection; original input, keys, messages and values are not saved."""

    def __init__(self, code: str, location: Iterable[object] = ()) -> None:
        self.code = code if code in TRACE_ERROR_CODES else TRACE_RESULT_MISMATCH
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
    if code == INVALID_TIMESTAMP:
        code = TRACE_CLOCK_INVALID
    elif violation.loc and violation.loc[-1] == "schema_id":
        code = TRACE_SCHEMA_UNKNOWN
    return TraceValidationError(code, violation.loc)
