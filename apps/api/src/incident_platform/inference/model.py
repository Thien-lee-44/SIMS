"""Define the requests, replies and usage shared by model adapters."""

import json
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import (
    BLANK_TEXT,
    INVALID_UNICODE,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER, find_json_value_problem
from incident_platform.contracts.timestamps import UtcTimestamp


def _require_unicode_scalars(value: str) -> str:
    # Text crosses into provider SDKs, traces and exports; a lone surrogate has no
    # UTF-8 encoding and would fail later when writing the request.
    if find_json_value_problem(value) is not None:
        raise PydanticCustomError(INVALID_UNICODE, "text must contain only Unicode scalar values")
    return value


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise PydanticCustomError(BLANK_TEXT, "text must not be empty or whitespace-only")
    return value


Text = Annotated[StrictStr, AfterValidator(_require_unicode_scalars)]
NonBlankText = Annotated[Text, AfterValidator(_require_non_blank)]
# Provider model names are not StableIds (for example "org/model-name"), but they are
# still single-line, trimmed identifiers.
ModelName = Annotated[
    StrictStr,
    StringConstraints(min_length=1, max_length=256, pattern=r"^\S(?:.*\S)?$"),
    AfterValidator(_require_unicode_scalars),
]
NonNegativeInt = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
PositiveInt = Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]
FiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]
SettingValue = StrictInt | FiniteFloat
SettingName = Literal["temperature", "top_p", "max_output_tokens", "seed"]
SETTING_NAMES: tuple[SettingName, ...] = ("temperature", "top_p", "max_output_tokens", "seed")
# One value type per setting, shared by the request and by what a provider reports as
# requested or applied, so a reported value cannot leave the setting's domain.
Temperature = Annotated[FiniteFloat, Field(ge=0)]
TopP = Annotated[FiniteFloat, Field(gt=0, le=1)]
_SETTING_VALUE_TYPES: dict[SettingName, TypeAdapter[SettingValue]] = {
    "temperature": TypeAdapter(Temperature),
    "top_p": TypeAdapter(TopP),
    "max_output_tokens": TypeAdapter(PositiveInt),
    "seed": TypeAdapter(NonNegativeInt),
}


class _ReadOnlyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ModelIdentity(_ReadOnlyModel):
    """Provider and model as requested or as the provider resolved them."""

    provider: StableId
    model_id: ModelName
    revision: ModelName | None
    revision_status: Literal["pinned", "provider_managed", "unavailable"]

    @model_validator(mode="after")
    def _revision_matches_status(self) -> Self:
        # An alias is never reported as a pinned revision, and a pinned one is never blank.
        if (self.revision_status == "pinned") != (self.revision is not None):
            raise_violations(
                [
                    ContractViolation(
                        "REVISION_STATUS_MISMATCH",
                        ("revision",),
                        "a revision is present exactly when revision_status is pinned",
                    )
                ]
            )
        return self


class GenerationSettings(_ReadOnlyModel):
    """The settings ID names the chosen request. A null value was not requested."""

    settings_id: StableId
    temperature: Temperature | None
    top_p: TopP | None
    max_output_tokens: PositiveInt | None
    seed: NonNegativeInt | None

    def requested(self, name: SettingName) -> SettingValue | None:
        value: SettingValue | None = getattr(self, name)
        return value


SETTING_UNSUPPORTED: Final = "unsupported"


class EffectiveSetting(_ReadOnlyModel):
    """What the provider actually applied for one setting (issue #76 AC2)."""

    name: SettingName
    requested: SettingValue | None
    effective: SettingValue | None
    status: Literal["applied", "not_requested", "unsupported", "provider_managed"]
    # A code, not prose: an adapter fills it, and free text could carry a provider
    # message  of any size (review of #86).
    reason: StableId | None

    @model_validator(mode="after")
    def _status_is_explained(self) -> Self:
        violations: list[ContractViolation] = []
        for field in ("requested", "effective"):
            value = getattr(self, field)
            if value is not None and not _in_setting_domain(self.name, value):
                violations.append(
                    ContractViolation(
                        "INVALID_SETTING_VALUE",
                        (field,),
                        f"the value is outside the domain of {self.name}",
                    )
                )
        if self.status == "applied" and self.effective is None:
            violations.append(
                ContractViolation(
                    "MISSING_EFFECTIVE_VALUE", ("effective",), "an applied setting needs its value"
                )
            )
        if self.status != "applied" and self.effective is not None:
            violations.append(
                ContractViolation(
                    "UNEXPECTED_EFFECTIVE_VALUE",
                    ("effective",),
                    "only an applied setting records an effective value",
                )
            )
        if self.status == "not_requested" and self.requested is not None:
            violations.append(
                ContractViolation(
                    "REQUESTED_SETTING_NOT_RECORDED",
                    ("status",),
                    "a requested setting cannot be recorded as not_requested",
                )
            )
        # Unsupported and provider-managed settings are never invented; they say why.
        if self.status in (SETTING_UNSUPPORTED, "provider_managed") and self.reason is None:
            violations.append(
                ContractViolation(
                    "MISSING_SETTING_REASON", ("reason",), "an unavailable setting needs a reason"
                )
            )
        raise_violations(violations)
        return self


def _in_setting_domain(name: SettingName, value: SettingValue) -> bool:
    try:
        _SETTING_VALUE_TYPES[name].validate_python(value)
    except ValidationError:
        return False
    return True


class PromptReference(_ReadOnlyModel):
    """Identify a prompt and the instructions selected for this call."""

    prompt_id: StableId
    instruction_set: StableId


class Message(_ReadOnlyModel):
    """One input message. There is no assistant role: calls carry no conversation
    history."""

    role: Literal["system", "user"]
    content: NonBlankText


def messages_with_json_input(instructions: str, material: dict[str, object]) -> tuple[Message, Message]:
    return (
        Message(role="system", content=instructions),
        Message(role="user", content=json.dumps(
            material, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )),
    )


class SourceToolKind(StrEnum):
    """Say which set of source rules an installed tool uses."""

    INCIDENT = "incident_sources"
    CASE = "case_sources"


class ToolDeclaration(_ReadOnlyModel):
    name: StableId
    source_kind: SourceToolKind | None = None

    @property
    def key(self) -> tuple[str, SourceToolKind | None]:
        return self.name, self.source_kind


class RunContext(_ReadOnlyModel):
    """Identity every LLM operation carries. B1 has no state_version."""

    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    state_version: NonNegativeInt | None
    role: StableId | None


ROLE_INPUT_FIELD: Final = "role_input"
ROLE_CALL_LIMITS_FIELD: Final = "role_call_limits"


class InferenceRequest(_ReadOnlyModel):
    call_id: StableId
    context: RunContext
    model: ModelIdentity
    settings: GenerationSettings
    prompt: PromptReference
    messages: Annotated[tuple[Message, ...], Field(min_length=1)]
    allowed_tools: Annotated[tuple[ToolDeclaration, ...], AfterValidator(reject_duplicates)]
    timeout_ms: PositiveInt

    @model_validator(mode="after")
    def _tool_names_are_unique(self) -> Self:
        names = [tool.name for tool in self.allowed_tools]
        if len(set(names)) != len(names):
            raise_violations(
                [
                    ContractViolation(
                        "DUPLICATE_TOOL_NAME",
                        ("allowed_tools",),
                        "each allowed tool name appears once",
                    )
                ]
            )
        return self

    def input_size(self) -> int:
        """Count characters in the messages and tool IDs sent to the provider.

        The port checks the limit before the call. When the tool registry finds
        a tool schema, count its text too.
        """
        messages = sum(len(message.content) for message in self.messages)
        tools = sum(len(tool.name) + len(tool.source_kind or "") for tool in self.allowed_tools)
        return messages + tools


class ToolRequest(_ReadOnlyModel):
    """A model-proposed tool call. Arguments stay raw, untrusted text: the tool
    executor validates them against the registered contract."""

    name: StableId
    source_kind: SourceToolKind | None = None
    arguments_json: Text

    @property
    def declaration(self) -> ToolDeclaration:
        return ToolDeclaration(name=self.name, source_kind=self.source_kind)


CALL_RESULTS_MISSING: Final = "call_results_missing"
CALL_MEASUREMENTS_MISSING: Final = "call_measurements_missing"


class Measurement(_ReadOnlyModel):
    """A provider-reported count: null with a reason when unavailable, never 0."""

    value: NonNegativeInt | None
    availability: Literal["reported", "unavailable"]
    reason: StableId | None  # a code, as for EffectiveSetting.reason

    @model_validator(mode="after")
    def _value_matches_availability(self) -> Self:
        if self.availability == "reported" and (self.value is None or self.reason is not None):
            raise_violations(
                [
                    ContractViolation(
                        "INVALID_REPORTED_MEASUREMENT",
                        ("value",),
                        "a reported measurement has a value and no reason",
                    )
                ]
            )
        if self.availability == "unavailable" and (self.value is not None or self.reason is None):
            raise_violations(
                [
                    ContractViolation(
                        "INVALID_UNAVAILABLE_MEASUREMENT",
                        ("value",),
                        "an unavailable measurement is null with a reason",
                    )
                ]
            )
        return self

    @classmethod
    def reported(cls, value: int) -> "Measurement":
        return cls(value=value, availability="reported", reason=None)

    @classmethod
    def unavailable(cls, reason: str) -> "Measurement":
        return cls(value=None, availability="unavailable", reason=reason)


class Usage(_ReadOnlyModel):
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement


class AdapterResponse(_ReadOnlyModel):
    """What an adapter returns for one call. The port revalidates it, because adapters
    wrap third-party SDKs."""

    resolved_model: ModelIdentity
    # Each setting at most once; the port then requires all of them.
    effective_settings: Annotated[
        tuple[EffectiveSetting, ...], Field(max_length=len(SETTING_NAMES))
    ]
    completion_text: Text | None
    tool_requests: tuple[ToolRequest, ...]
    finish_reason: StableId | None
    usage: Usage

    def output_size(self) -> int:
        """Characters of untrusted provider output the port would pass downstream."""
        text = len(self.completion_text) if self.completion_text is not None else 0
        tools = sum(
            len(tool.name) + len(tool.source_kind or "") + len(tool.arguments_json)
            for tool in self.tool_requests
        )
        return text + tools


class InferenceLimits(_ReadOnlyModel):
    """Time and size limits the app sets for model calls.

    They protect the port and its consumers; they are configuration, not experiment
    factors, and are independent of the generation settings sent to the provider.
    """

    max_input_chars: PositiveInt
    max_tools: PositiveInt
    max_output_chars: PositiveInt
    max_tool_requests: PositiveInt
    max_timeout_ms: PositiveInt


class Timing(_ReadOnlyModel):
    """Port-measured wall clock; distinct from provider-reported latency."""

    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt


CALL_COMPLETED: Final = "completed"
CALL_CANCELLED: Final = "cancelled"
CALL_TIMED_OUT: Final = "timeout"
CALL_PROVIDER_ERROR: Final = "provider_error"
CALL_REJECTED: Final = "rejected"


CallStatus = Literal["completed", "timeout", "provider_error", "cancelled", "rejected"]
UNREGISTERED_TOOL_REQUEST: Final = "UNREGISTERED_TOOL_REQUEST"
INPUT_TOO_LARGE: Final = "INPUT_TOO_LARGE"
TIMEOUT_TOO_LONG: Final = "TIMEOUT_TOO_LONG"
TOO_MANY_TOOLS: Final = "TOO_MANY_TOOLS"
INVALID_ADAPTER_RESPONSE: Final = "INVALID_ADAPTER_RESPONSE"
PROVIDER_MISMATCH: Final = "PROVIDER_MISMATCH"
ADAPTER_FAILURE: Final = "ADAPTER_FAILURE"


CALL_ERROR_CANCELLED: Final = "CANCELLED"
CALL_ERROR_TIMEOUT: Final = "TIMEOUT"
MODEL_OUTPUT_TOO_LARGE: Final = "OUTPUT_TOO_LARGE"
INFERENCE_REQUEST_INVALID: Final = "INVALID_REQUEST"


CALL_ERROR_PROVIDER: Final = "PROVIDER_ERROR"


ErrorCode = Literal[
    "TIMEOUT",
    "PROVIDER_ERROR",
    "ADAPTER_FAILURE",
    "CANCELLED",
    "INPUT_TOO_LARGE",
    "TOO_MANY_TOOLS",
    "TIMEOUT_TOO_LONG",
    "PROVIDER_MISMATCH",
    "OUTPUT_TOO_LARGE",
    "UNREGISTERED_TOOL_REQUEST",
    "INVALID_ADAPTER_RESPONSE",
]
# Which codes each failed status may carry, so failure accounting in RunRecord and
# trace exports cannot disagree with the status (review of #86).
STATUS_ERROR_CODES: dict[CallStatus, frozenset[ErrorCode]] = {
    CALL_COMPLETED: frozenset(),
    CALL_TIMED_OUT: frozenset({CALL_ERROR_TIMEOUT}),
    CALL_CANCELLED: frozenset({CALL_ERROR_CANCELLED}),
    CALL_PROVIDER_ERROR: frozenset({CALL_ERROR_PROVIDER, ADAPTER_FAILURE}),
    CALL_REJECTED: frozenset(
        {
            INPUT_TOO_LARGE,
            TOO_MANY_TOOLS,
            TIMEOUT_TOO_LONG,
            PROVIDER_MISMATCH,
            MODEL_OUTPUT_TOO_LARGE,
            UNREGISTERED_TOOL_REQUEST,
            INVALID_ADAPTER_RESPONSE,
        }
    ),
}


# Rejections decided from the request alone, before the adapter is invoked. A provider
# mismatch can be either (the requested provider, or the model the provider resolved).
PRE_CALL_ERROR_CODES: frozenset[ErrorCode] = frozenset(
    {INPUT_TOO_LARGE, TOO_MANY_TOOLS, TIMEOUT_TOO_LONG}
)
POST_CALL_ERROR_CODES: frozenset[ErrorCode] = frozenset(
    {MODEL_OUTPUT_TOO_LARGE, UNREGISTERED_TOOL_REQUEST, INVALID_ADAPTER_RESPONSE}
)


class CallError(_ReadOnlyModel):
    """A failure description without provider message text, which may echo secrets or
    input: only a code, the exception type and provider metadata."""

    code: ErrorCode
    error_type: StableId | None
    provider_code: StableId | None
    retryable: StrictBool | None


class InferenceResult(_ReadOnlyModel):
    call_id: StableId
    context: RunContext
    status: CallStatus
    requested_model: ModelIdentity
    resolved_model: ModelIdentity | None
    effective_settings: tuple[EffectiveSetting, ...]
    completion_text: Text | None
    tool_requests: tuple[ToolRequest, ...]
    finish_reason: StableId | None
    usage: Usage
    timing: Timing
    error: CallError | None
    # Whether the port handed the request to the adapter, so the provider may have been
    # called (and may bill) even when the result is rejected. LLM-call counts use this
    # instead of inferring it from the status (review of #87).
    adapter_invoked: StrictBool

    @model_validator(mode="after")
    def _outcome_is_consistent(self) -> Self:
        violations: list[ContractViolation] = []
        completed = self.status == CALL_COMPLETED
        code = self.error.code if self.error is not None else None
        if self.status != CALL_REJECTED or code in POST_CALL_ERROR_CODES:
            invoked: bool | None = True
        elif code in PRE_CALL_ERROR_CODES:
            invoked = False
        else:  # PROVIDER_MISMATCH: before the call or about the resolved model
            invoked = None
        if invoked is not None and self.adapter_invoked != invoked:
            violations.append(
                ContractViolation(
                    "ADAPTER_INVOCATION_MISMATCH",
                    ("adapter_invoked",),
                    "adapter_invoked must match the status and error code",
                )
            )
        if completed != (self.error is None):
            violations.append(
                ContractViolation(
                    "STATUS_ERROR_MISMATCH",
                    ("error",),
                    "exactly the non-completed calls carry an error",
                )
            )
        elif self.error is not None and self.error.code not in STATUS_ERROR_CODES[self.status]:
            violations.append(
                ContractViolation(
                    "STATUS_ERROR_CODE_MISMATCH",
                    ("error", "code"),
                    f"a {self.status} call cannot carry error code {self.error.code}",
                )
            )
        if completed and self.resolved_model is None:
            violations.append(
                ContractViolation(
                    "MISSING_RESOLVED_MODEL",
                    ("resolved_model",),
                    "a completed call records the resolved model",
                )
            )
        if not completed and (self.completion_text is not None or self.tool_requests):
            violations.append(
                ContractViolation(
                    "UNEXPECTED_COMPLETION",
                    ("completion_text",),
                    "only a completed call carries a completion",
                )
            )
        names = [setting.name for setting in self.effective_settings]
        if len(set(names)) != len(names):
            violations.append(
                ContractViolation(
                    "DUPLICATE_EFFECTIVE_SETTING",
                    ("effective_settings",),
                    "each setting is recorded once",
                )
            )
        raise_violations(violations)
        return self
