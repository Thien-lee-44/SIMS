"""Exact immutable trace_record@2.0.0 inspection claims, never authority."""

from collections.abc import Mapping
from typing import Annotated, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    StrictBool,
    StrictStr,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from incident_platform.contracts.envelope import (
    SCHEMA_ID_PATTERN,
    SCHEMA_VERSION_PATTERN,
    EnvelopeError,
    check_envelope,
)
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.b4_config_hash import B4ConfigHashV7
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6
from incident_platform.experiments.fixed_role_hashes import ConfigHashV4
from incident_platform.experiments.output_config_hash import ConfigHashV5
from incident_platform.experiments.observed_native_hash import ObservedConfigHashV8
from incident_platform.experiments.paired_records import ConfigHashV3
from incident_platform.experiments.pilot_records import ComputedIdentity
from incident_platform.inference.model import (
    POST_CALL_ERROR_CODES,
    PRE_CALL_ERROR_CODES,
    STATUS_ERROR_CODES,
    CallStatus,
    EffectiveSetting,
    ErrorCode,
    ModelIdentity,
    NonNegativeInt,
    PositiveInt,
    PromptReference,
    ToolDeclaration,
    Usage,
)
from incident_platform.sop.evaluation_sources import (
    DtContextArtifactRef,
    DtSnapshotRef,
    EvidenceSourceRef,
    SopSourceRef,
)
from incident_platform.state.binding import StateBinding
from incident_platform.state.transition import TRANSITION_RULES_VERSION
from incident_platform.tracing._source import trace_source
from incident_platform.tracing.errors import (
    REGISTERED_FIELD_TOKENS,
    TraceValidationError,
    pydantic_rejection,
)

TRACE_SCHEMA_ID = "trace_record"
TRACE_SCHEMA_VERSION = "2.0.0"
SUPPORTED_TRACE_VERSIONS = frozenset({TRACE_SCHEMA_VERSION})


class _TraceModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


def _require(condition: bool, code: str, location: tuple[str | int, ...] = ()) -> None:
    if not condition:
        raise_violations([ContractViolation(code, location, "trace contract mismatch")])


class UnavailableConfigIdentity(_TraceModel):
    status: Literal["unavailable"]
    value: None
    reason: Literal["legacy-unavailable", "not-computed", "source-unavailable"]


ConfigIdentity = Annotated[
    ComputedIdentity | UnavailableConfigIdentity, Field(discriminator="status")
]


class ConfigRef(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["1.0.0", "2.0.0"]
    config_id: StableId
    config_hash: ConfigIdentity

    @model_validator(mode="after")
    def _identity(self) -> Self:
        identity = self.config_hash
        if self.schema_version == "1.0.0":
            _require(
                isinstance(identity, UnavailableConfigIdentity)
                and identity.reason == "legacy-unavailable",
                "TRACE_RESULT_MISMATCH",
            )
        elif isinstance(identity, ComputedIdentity):
            _require(identity.projection_id == "experiment-config-r2", "TRACE_RESULT_MISMATCH")
        return self


class ConfigRefV3(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["3.0.0"]
    config_id: StableId
    config_hash: ConfigHashV3


class ConfigRefV4(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["4.0.0"]
    config_id: StableId
    config_hash: ConfigHashV4


class ConfigRefV5(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["5.0.0"]
    config_id: StableId
    config_hash: ConfigHashV5


class ConfigRefV6(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["6.0.0"]
    config_id: StableId
    config_hash: ConfigHashV6


class ConfigRefV7(_TraceModel):
    """Separate B4 config identity; earlier B1/B2/B3 trace readers unchanged."""

    schema_id: Literal["experiment_config"]
    schema_version: Literal["7.0.0"]
    config_id: StableId
    config_hash: B4ConfigHashV7


class ConfigRefV8(_TraceModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["8.0.0"]
    config_id: StableId
    config_hash: ObservedConfigHashV8


class InputRef(_TraceModel):
    input_id: StableId
    representation: Literal[
        "raw_evidence_sequence",
        "inference_request",
        "structured_output",
        "tool_arguments",
        "tool_result",
    ]


class AvailableInput(_TraceModel):
    status: Literal["available"]
    reference: InputRef


class UnavailableInput(_TraceModel):
    status: Literal["unavailable"]
    reason: Literal["not-assembled", "invalid-request", "not-retained", "not-applicable"]


InputAvailability = Annotated[AvailableInput | UnavailableInput, Field(discriminator="status")]


class RoleRef(_TraceModel):
    role_id: StableId
    role_version: StableId


class AgentActor(_TraceModel):
    kind: Literal["agent"]
    agent_id: StableId
    role: RoleRef | None


class ComponentActor(_TraceModel):
    kind: Literal["component"]
    component_id: StableId


Actor = Annotated[AgentActor | ComponentActor, Field(discriminator="kind")]


class StateBasis(_TraceModel):
    kind: Literal["incident_state"]
    state: StateBinding


class RawEvidenceBasis(_TraceModel):
    kind: Literal["raw_evidence"]
    state_version: None
    input: InputAvailability

    @model_validator(mode="after")
    def _representation(self) -> Self:
        if isinstance(self.input, AvailableInput):
            _require(
                self.input.reference.representation
                in ("raw_evidence_sequence", "inference_request"),
                "TRACE_RESULT_MISMATCH",
            )
        return self


ExecutionBasis = Annotated[StateBasis | RawEvidenceBasis, Field(discriminator="kind")]


class AvailableRequest(_TraceModel):
    status: Literal["available"]
    call_id: StableId
    model: ModelIdentity
    prompt: PromptReference
    settings_version: StableId
    input: InputRef
    allowed_tools: tuple[ToolDeclaration, ...]

    @model_validator(mode="after")
    def _request(self) -> Self:
        _require(self.input.representation == "inference_request", "TRACE_RESULT_MISMATCH")
        names = [tool.name for tool in self.allowed_tools]
        _require(len(names) == len(set(names)), "TRACE_RESULT_MISMATCH", ("allowed_tools",))
        return self


class UnavailableRequest(_TraceModel):
    status: Literal["unavailable"]
    reason: Literal["not-assembled", "invalid-request", "not-retained"]


RequestObservation = Annotated[AvailableRequest | UnavailableRequest, Field(discriminator="status")]


class RoleOperation(_TraceModel):
    kind: Literal["role_action"]
    role: RoleRef
    agent_id: StableId


class LlmOperation(_TraceModel):
    kind: Literal["llm_call"]
    request: RequestObservation


class ToolContract(_TraceModel):
    schema_id: StableId
    schema_version: StableId

    @model_validator(mode="after")
    def _syntax(self) -> Self:
        _require(
            SCHEMA_ID_PATTERN.fullmatch(self.schema_id) is not None,
            "UNKNOWN_SCHEMA_ID",
            ("schema_id",),
        )
        _require(
            SCHEMA_VERSION_PATTERN.fullmatch(self.schema_version) is not None,
            "INVALID_SCHEMA_VERSION",
            ("schema_version",),
        )
        return self


class ToolPolicy(_TraceModel):
    allowlist_id: StableId
    allowlist_version: StableId
    permission_policy_id: StableId
    permission_policy_version: StableId


class ToolOperation(_TraceModel):
    kind: Literal["tool_call"]
    tool: ToolDeclaration
    input_contract: ToolContract
    output_contract: ToolContract
    arguments: InputAvailability
    requesting_call_id: StableId | None
    request_ordinal: NonNegativeInt | None
    policy: ToolPolicy

    @model_validator(mode="after")
    def _request(self) -> Self:
        _require(
            (self.requesting_call_id is None) == (self.request_ordinal is None),
            "TRACE_SOURCE_LINK_INVALID",
        )
        if isinstance(self.arguments, AvailableInput):
            _require(
                self.arguments.reference.representation == "tool_arguments", "TRACE_RESULT_MISMATCH"
            )
        return self


class DeltaRef(_TraceModel):
    schema_id: Literal["state_delta"]
    schema_version: Literal["1.0.0"]
    delta_id: StableId
    transition_rules_version: StableId

    @model_validator(mode="after")
    def _rules(self) -> Self:
        _require(
            self.transition_rules_version == TRANSITION_RULES_VERSION,
            "TRACE_RESULT_MISMATCH",
            ("transition_rules_version",),
        )
        return self


class StateOperation(_TraceModel):
    kind: Literal["state_transition"]
    operation: Literal["evaluate_delta", "commit_delta"]
    delta: DeltaRef


class ValidationOperation(_TraceModel):
    kind: Literal["validation"]
    validator_id: StableId
    validator_version: StableId
    candidate: InputRef


class VerificationOperation(_TraceModel):
    kind: Literal["verification"]
    verifier_id: StableId
    verifier_version: StableId
    candidate: InputRef


class RoutingOperation(_TraceModel):
    kind: Literal["routing"]
    policy_id: StableId
    policy_version: StableId
    decision_id: StableId


class TerminalOperation(_TraceModel):
    kind: Literal["terminal_decision"]
    candidate: InputRef
    validation_action_id: StableId
    verification_action_id: StableId


Operation = Annotated[
    RoleOperation
    | LlmOperation
    | ToolOperation
    | StateOperation
    | ValidationOperation
    | VerificationOperation
    | RoutingOperation
    | TerminalOperation,
    Field(discriminator="kind"),
]
OperationKind = Literal[
    "role_action",
    "llm_call",
    "tool_call",
    "state_transition",
    "validation",
    "verification",
    "routing",
    "terminal_decision",
]


class ActionLink(_TraceModel):
    kind: Literal["action"]
    action_id: StableId


class InputLink(_TraceModel):
    kind: Literal["input"]
    reference: InputRef


class EvidenceLink(_TraceModel):
    kind: Literal["evidence"]
    reference: EvidenceSourceRef


class SopLink(_TraceModel):
    kind: Literal["sop"]
    reference: SopSourceRef


class DtSnapshotLink(_TraceModel):
    kind: Literal["dt_snapshot"]
    reference: DtSnapshotRef


class DtContextLink(_TraceModel):
    kind: Literal["dt_context"]
    reference: DtContextArtifactRef


SourceLink = Annotated[
    ActionLink | InputLink | EvidenceLink | SopLink | DtSnapshotLink | DtContextLink,
    Field(discriminator="kind"),
]


def _registered_field(value: str) -> str:
    if value not in REGISTERED_FIELD_TOKENS:
        raise PydanticCustomError("TRACE_RESULT_MISMATCH", "unregistered field token")
    return value


class FieldLocation(_TraceModel):
    kind: Literal["field"]
    name: Annotated[StrictStr, AfterValidator(_registered_field)]


class IndexLocation(_TraceModel):
    kind: Literal["index"]
    value: NonNegativeInt


class UnrecognizedLocation(_TraceModel):
    kind: Literal["unrecognized"]


LocationToken = Annotated[
    FieldLocation | IndexLocation | UnrecognizedLocation,
    Field(discriminator="kind"),
]
DiagnosticCode = Literal[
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
    "INVALID_REQUEST",
    "INVALID_ARGUMENTS",
    "INVALID_RESULT",
    "UNREGISTERED_OPERATION",
    "DISALLOWED_OPERATION",
    "PERMISSION_DENIED",
    "STATE_VERSION_CONFLICT",
    "STATE_TRANSITION_REJECTED",
    "COMMIT_OUTCOME_UNKNOWN",
    "VALIDATION_FAILED",
    "VERIFICATION_UNSUPPORTED",
    "VERIFICATION_UNCERTAIN",
    "POLICY_REJECTED",
    "OPERATION_ERROR",
]


class Diagnostic(_TraceModel):
    code: DiagnosticCode
    location: tuple[LocationToken, ...]
    exception_kind: (
        Literal[
            "timeout",
            "cancelled",
            "validation_error",
            "provider_error",
            "runtime_error",
            "other",
        ]
        | None
    )


class InferenceObservation(_TraceModel):
    call_id: StableId
    status: CallStatus
    requested_model: ModelIdentity
    resolved_model: ModelIdentity | None
    effective_settings: tuple[EffectiveSetting, ...]
    adapter_invoked: StrictBool
    usage: Usage
    error_code: ErrorCode | None

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if self.status == "completed":
            _require(
                self.error_code is None and self.resolved_model is not None, "TRACE_RESULT_MISMATCH"
            )
        else:
            _require(self.error_code in STATUS_ERROR_CODES[self.status], "TRACE_RESULT_MISMATCH")
        invoked = None
        if self.status != "rejected" or self.error_code in POST_CALL_ERROR_CODES:
            invoked = True
        elif self.error_code in PRE_CALL_ERROR_CODES:
            invoked = False
        if invoked is not None:
            _require(self.adapter_invoked == invoked, "TRACE_RESULT_MISMATCH")
        names = [setting.name for setting in self.effective_settings]
        _require(len(names) == len(set(names)), "TRACE_RESULT_MISMATCH")
        return self


class UnavailableResult(_TraceModel):
    kind: OperationKind
    observation: Literal["unavailable"]
    reason: Literal["rejected-before-result", "operation-error", "timeout", "cancelled"]


class RoleResult(_TraceModel):
    kind: Literal["role_action"]
    observation: Literal["available"]
    result_input: InputAvailability


class LlmResult(_TraceModel):
    kind: Literal["llm_call"]
    observation: Literal["available"]
    inference: InferenceObservation
    request_observation: RequestObservation


class ToolResult(_TraceModel):
    kind: Literal["tool_call"]
    observation: Literal["available"]
    handler_invoked: StrictBool
    output: InputAvailability


class NotCommitted(_TraceModel):
    status: Literal["not-committed"]


class ReceiptClaim(_TraceModel):
    status: Literal["receipt"]
    receipt_id: StableId


CommitmentObservation = Annotated[NotCommitted | ReceiptClaim, Field(discriminator="status")]


class StateResult(_TraceModel):
    kind: Literal["state_transition"]
    observation: Literal["available"]
    after: StateBinding
    commitment: CommitmentObservation


class ValidationResult(_TraceModel):
    kind: Literal["validation"]
    observation: Literal["available"]
    verdict: Literal["valid", "invalid"]
    finding_action_ids: tuple[StableId, ...]


class VerificationResult(_TraceModel):
    kind: Literal["verification"]
    observation: Literal["available"]
    verdict: Literal["supported", "unsupported", "uncertain"]
    finding_action_ids: tuple[StableId, ...]


class RoutingResult(_TraceModel):
    kind: Literal["routing"]
    observation: Literal["available"]
    decision: Literal["invoke_role", "retrieve", "replan", "terminal_candidate"]
    reason_codes: Annotated[
        tuple[
            Literal[
                "uncertainty",
                "conflict",
                "missing_information",
                "verification_needed",
                "risk",
                "policy_limit",
                "policy_terminal",
            ],
            ...,
        ],
        Field(min_length=1),
    ]
    related_action_ids: tuple[StableId, ...]


class TerminalResult(_TraceModel):
    kind: Literal["terminal_decision"]
    observation: Literal["available"]
    disposition: Literal["proposal", "accepted"]
    terminal_status: Literal["final_recommendation", "handoff"]
    acceptance_action_id: StableId | None


AvailableResult = Annotated[
    RoleResult
    | LlmResult
    | ToolResult
    | StateResult
    | ValidationResult
    | VerificationResult
    | RoutingResult
    | TerminalResult,
    Field(discriminator="kind"),
]
OperationResult = Annotated[AvailableResult | UnavailableResult, Field(discriminator="observation")]


class StartDetails(_TraceModel):
    operation: Operation
    source_links: tuple[SourceLink, ...]


class FinishDetails(_TraceModel):
    operation: Operation
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    duration_ms: NonNegativeInt
    result: OperationResult
    diagnostics: tuple[Diagnostic, ...]


class _Event(_TraceModel):
    event_id: StableId
    sequence: NonNegativeInt
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    config_id: StableId
    action_id: StableId
    parent_action_id: StableId | None
    retry_of_action_id: StableId | None
    actor: Actor
    basis: ExecutionBasis
    recorded_at: UtcTimestamp


class StartedEvent(_Event):
    phase: Literal["started"]
    details: StartDetails


class FinishedEvent(_Event):
    phase: Literal["finished"]
    details: FinishDetails


Event = Annotated[StartedEvent | FinishedEvent, Field(discriminator="phase")]


class TraceLimits(_TraceModel):
    max_actions: PositiveInt
    max_events: PositiveInt
    max_total_bytes: PositiveInt
    max_event_bytes: PositiveInt
    max_diagnostics_per_action: PositiveInt
    max_source_links_per_action: NonNegativeInt
    max_parent_depth: PositiveInt

    @model_validator(mode="after")
    def _capacity(self) -> Self:
        _require(2 * self.max_actions <= self.max_events, "TRACE_LIMIT_EXCEEDED")
        return self


class _TraceRecord(_TraceModel):
    _supported_versions: ClassVar[frozenset[str]]
    schema_id: Literal["trace_record"]
    schema_version: Literal["2.0.0", "3.0.0", "4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0"]
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    config: ConfigRef | ConfigRefV3 | ConfigRefV4 | ConfigRefV5 | ConfigRefV6 | ConfigRefV7 | ConfigRefV8
    retry_of_run_id: StableId | None
    capture_status: Literal["open", "sealed"]
    limits: TraceLimits
    events: tuple[Event, ...]

    @model_validator(mode="wrap")
    @classmethod
    def _source_and_safe_errors(
        cls,
        value: object,
        handler: ModelWrapValidatorHandler[Self],
    ) -> Self:
        try:
            document = trace_source(value)
        except SourceSnapshotError as exc:
            violation = exc.violations[0]
            raise TraceValidationError("TRACE_RESULT_MISMATCH", violation.loc) from None
        if find_json_value_problem(document) is not None:
            raise TraceValidationError("INVALID_JSON")
        if not isinstance(document, Mapping):
            raise TraceValidationError("INVALID_JSON")
        try:
            check_envelope(document, TRACE_SCHEMA_ID, cls._supported_versions)
        except EnvelopeError as exc:
            raise TraceValidationError(
                exc.code.value,
                ("schema_version",) if "VERSION" in exc.code.value else ("schema_id",),
            ) from None
        try:
            return handler(document)
        except ValidationError as exc:
            raise pydantic_rejection(exc) from None

    @model_validator(mode="after")
    def _inspect_lifecycle(self) -> Self:
        from incident_platform.tracing.validation import validate_lifecycle

        validate_lifecycle(self)
        return self


class TraceRecordV2(_TraceRecord):
    schema_version: Literal["2.0.0"]
    config: ConfigRef
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"2.0.0"})


class TraceRecordV3(_TraceRecord):
    """The unchanged action lifecycle bound to exact experiment_config@3.0.0."""

    schema_version: Literal["3.0.0"]
    config: ConfigRefV3
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"3.0.0"})


class TraceRecordV4(_TraceRecord):
    """Existing lifecycle bound to the exact frozen config4 reference."""

    schema_version: Literal["4.0.0"]
    config: ConfigRefV4
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"4.0.0"})


class TraceRecordV5(_TraceRecord):
    """Unchanged actual-action lifecycle bound to exact common-tool config5."""

    schema_version: Literal["5.0.0"]
    config: ConfigRefV5
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"5.0.0"})


class TraceRecordV6(_TraceRecord):
    """Actual active-State/raw action lifecycle; terminal commands have a typed companion."""

    schema_version: Literal["6.0.0"]
    config: ConfigRefV6
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"6.0.0"})


class TraceRecordV7(_TraceRecord):
    """Exact B4 action lifecycle; events still require actual owner provenance."""

    schema_version: Literal["7.0.0"]
    config: ConfigRefV7
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"7.0.0"})


class TraceRecordV8(_TraceRecord):
    """Same actual-action lifecycle, bound to exact source2/output4 config8."""

    schema_version: Literal["8.0.0"]
    config: ConfigRefV8
    _supported_versions: ClassVar[frozenset[str]] = frozenset({"8.0.0"})
