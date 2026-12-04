"""Define action trace records and check how their events fit together."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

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

from incident_platform.contracts.artifact_references import ArtifactHash
from incident_platform.contracts.envelope import SCHEMA_ID_PATTERN
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.experiment_hashes import (
    BenchmarkConfigHash,
    FiveRoleConfigHash,
    RunConfigHash,
    ToolRunConfigHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import SourceCopyError
from incident_platform.contracts.strict_json import INVALID_JSON, find_json_value_problem
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_SETTINGS_HASH_RULE,
    ComputedIdentity,
)
from incident_platform.experiments.storage.paired_records import RawAndStateConfigHash
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_REJECTED,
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
    EvidenceSourceRef,
    MapReference,
    SopSourceRef,
)
from incident_platform.state.binding import StateBinding
from incident_platform.state.delta import StateDeltaKind
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE
from incident_platform.tracing._source import trace_source
from incident_platform.tracing.errors import (
    REGISTERED_FIELD_TOKENS,
    TRACE_LIMIT_EXCEEDED,
    TRACE_RESULT_MISMATCH,
    TRACE_SCHEMA_UNKNOWN,
    TRACE_SOURCE_LINK_INVALID,
    TraceValidationError,
    pydantic_rejection,
)

BASIC_RUN_TRACE_KIND: Final = "basic_run_trace"
RAW_AND_STATE_TRACE_KIND: Final = "raw_and_state_trace"
TOOL_RUN_TRACE_KIND: Final = "tool_run_trace"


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
    reason: Literal["not-computed", "source-unavailable"]


ConfigIdentity = Annotated[
    ComputedIdentity | UnavailableConfigIdentity, Field(discriminator="status")
]


class EvidenceRunSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: ConfigIdentity

    @model_validator(mode="after")
    def _identity(self) -> Self:
        identity = self.config_hash
        if isinstance(identity, ComputedIdentity):
            _require(identity.hash_fields == EVIDENCE_RUN_SETTINGS_HASH_RULE, TRACE_RESULT_MISMATCH)
        return self


class RawAndStateSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: RawAndStateConfigHash


class FiveRoleSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: FiveRoleConfigHash


class SourceToolSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: ToolRunConfigHash


class ModelBenchmarkSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: BenchmarkConfigHash


class CampaignSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: RunConfigHash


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
    reason: Literal["not-assembled", "invalid-request", "not_saved", "not-applicable"]


InputAvailability = Annotated[AvailableInput | UnavailableInput, Field(discriminator="status")]


class RoleRef(_TraceModel):
    role_id: StableId
    role_version: StableId


class AgentActor(_TraceModel):
    kind: Literal["agent"]
    agent_id: StableId
    role: RoleRef | None

    @classmethod
    def for_role(cls, role_id: str, role_version: str) -> Self:
        return cls(
            kind="agent",
            agent_id=f"role_{role_id}",
            role=RoleRef(role_id=role_id, role_version=role_version),
        )


class ComponentActor(_TraceModel):
    kind: Literal["component"]
    component_id: StableId


Actor = Annotated[AgentActor | ComponentActor, Field(discriminator="kind")]


INCIDENT_STATE_TRACE_BASIS: Final = "incident_state"
RAW_EVIDENCE_TRACE_BASIS: Final = "raw_evidence"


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
                TRACE_RESULT_MISMATCH,
            )
        return self


ExecutionBasis = Annotated[StateBasis | RawEvidenceBasis, Field(discriminator="kind")]


class AvailableRequest(_TraceModel):
    status: Literal["available"]
    call_id: StableId
    model: ModelIdentity
    prompt: PromptReference
    settings_id: StableId
    input: InputRef
    allowed_tools: tuple[ToolDeclaration, ...]

    @model_validator(mode="after")
    def _request(self) -> Self:
        _require(self.input.representation == "inference_request", TRACE_RESULT_MISMATCH)
        names = [tool.name for tool in self.allowed_tools]
        _require(len(names) == len(set(names)), TRACE_RESULT_MISMATCH, ("allowed_tools",))
        return self


class UnavailableRequest(_TraceModel):
    status: Literal["unavailable"]
    reason: Literal["not-assembled", "invalid-request", "not_saved"]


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

    @model_validator(mode="after")
    def _syntax(self) -> Self:
        _require(
            SCHEMA_ID_PATTERN.fullmatch(self.schema_id) is not None,
            TRACE_SCHEMA_UNKNOWN,
            ("schema_id",),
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
            TRACE_SOURCE_LINK_INVALID,
        )
        if isinstance(self.arguments, AvailableInput):
            _require(
                self.arguments.reference.representation == "tool_arguments", TRACE_RESULT_MISMATCH
            )
        return self


class DeltaRef(_TraceModel):
    schema_id: StateDeltaKind
    delta_id: StableId
    change_rule: StableId

    @model_validator(mode="after")
    def _rules(self) -> Self:
        _require(
            self.change_rule == OPEN_INCIDENT_CHANGE_RULE,
            TRACE_RESULT_MISMATCH,
            ("change_rule",),
        )
        return self


class StateOperation(_TraceModel):
    kind: Literal["state_transition"]
    operation: Literal["evaluate_delta", "commit_delta"]
    delta: DeltaRef


class ValidationOperation(_TraceModel):
    kind: Literal["validation"]
    validator_id: StableId
    validator_settings_hash: StableId
    candidate: InputRef


class VerificationOperation(_TraceModel):
    kind: Literal["verification"]
    verifier_id: StableId
    verifier_version: StableId
    candidate: InputRef


class RoutingOperation(_TraceModel):
    kind: Literal["routing"]
    policy_id: StableId
    decision_id: StableId


class DecisionOperation(_TraceModel):
    kind: Literal["output_decision"]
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
    | DecisionOperation,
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
    "output_decision",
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


class MapLink(_TraceModel):
    kind: Literal["building_map"]
    reference: MapReference


class DtContextLink(_TraceModel):
    kind: Literal["dt_context"]
    reference: DtContextArtifactRef


SourceLink = Annotated[
    ActionLink | InputLink | EvidenceLink | SopLink | MapLink | DtContextLink,
    Field(discriminator="kind"),
]


def _registered_field(value: str) -> str:
    if value not in REGISTERED_FIELD_TOKENS:
        raise PydanticCustomError(TRACE_RESULT_MISMATCH, "unregistered field token")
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
ActionIssueCode = Literal[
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


class ActionIssue(_TraceModel):
    code: ActionIssueCode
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
        if self.status == CALL_COMPLETED:
            _require(
                self.error_code is None and self.resolved_model is not None, TRACE_RESULT_MISMATCH
            )
        else:
            _require(self.error_code in STATUS_ERROR_CODES[self.status], TRACE_RESULT_MISMATCH)
        invoked = None
        if self.status != CALL_REJECTED or self.error_code in POST_CALL_ERROR_CODES:
            invoked = True
        elif self.error_code in PRE_CALL_ERROR_CODES:
            invoked = False
        if invoked is not None:
            _require(self.adapter_invoked == invoked, TRACE_RESULT_MISMATCH)
        names = [setting.name for setting in self.effective_settings]
        _require(len(names) == len(set(names)), TRACE_RESULT_MISMATCH)
        return self


TRACE_REJECTED_REASON: Final = "rejected-before-result"
TRACE_ERROR_REASON: Final = "operation-error"
TRACE_TIMEOUT_REASON: Final = "timeout"


TRACE_CANCELLED_REASON: Final = "cancelled"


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


TRACE_VERDICT_SUPPORTED: Final = "supported"
TRACE_VERDICT_UNSUPPORTED: Final = "unsupported"
TRACE_VERDICT_UNCERTAIN: Final = "uncertain"


class VerificationResult(_TraceModel):
    kind: Literal["verification"]
    observation: Literal["available"]
    verdict: Literal["supported", "unsupported", "uncertain"]
    finding_action_ids: tuple[StableId, ...]


TRACE_ROUTE_POLICY_HANDOFF: Final = "policy_handoff"


class RoutingResult(_TraceModel):
    kind: Literal["routing"]
    observation: Literal["available"]
    decision: Literal["invoke_role", "retrieve", "replan", "finish_candidate"]
    reason_codes: Annotated[
        tuple[
            Literal[
                "uncertainty",
                "conflict",
                "missing_information",
                "verification_needed",
                "risk",
                "policy_limit",
                "policy_handoff",
            ],
            ...,
        ],
        Field(min_length=1),
    ]
    related_action_ids: tuple[StableId, ...]


TRACE_DECISION_RECOMMENDATION: Final = "final_recommendation"
TRACE_DECISION_HANDOFF: Final = "handoff"


TRACE_DECISION_PROPOSED: Final = "proposal"
TRACE_DECISION_ACCEPTED: Final = "accepted"


class DecisionResult(_TraceModel):
    kind: Literal["output_decision"]
    observation: Literal["available"]
    disposition: Literal["proposal", "accepted"]
    decision_status: Literal["final_recommendation", "handoff"]
    acceptance_action_id: StableId | None


AvailableResult = Annotated[
    RoleResult
    | LlmResult
    | ToolResult
    | StateResult
    | ValidationResult
    | VerificationResult
    | RoutingResult
    | DecisionResult,
    Field(discriminator="kind"),
]
OperationResult = Annotated[AvailableResult | UnavailableResult, Field(discriminator="observation")]


class StartDetails(_TraceModel):
    operation: Operation
    source_links: tuple[SourceLink, ...]


TRACE_ACTION_SUCCEEDED: Final = "succeeded"
TRACE_ACTION_REJECTED: Final = "rejected"
TRACE_ACTION_TIMED_OUT: Final = "timeout"
TRACE_ACTION_ERROR: Final = "error"


TRACE_ACTION_CANCELLED: Final = "cancelled"


class FinishDetails(_TraceModel):
    operation: Operation
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled"]
    duration_ms: NonNegativeInt
    result: OperationResult
    issues: tuple[ActionIssue, ...]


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
    max_issues_per_action: PositiveInt
    max_source_links_per_action: NonNegativeInt
    max_parent_depth: PositiveInt

    @model_validator(mode="after")
    def _capacity(self) -> Self:
        _require(2 * self.max_actions <= self.max_events, TRACE_LIMIT_EXCEEDED)
        return self


class FixedRoleProfileHash(ArtifactHash):
    status: Literal["computed"]
    hash_fields: Literal["fixed_role_profile"]


class FixedRoleSettingsReference(_TraceModel):
    config_id: StableId
    config_hash: FixedRoleProfileHash


class _TraceRecord(_TraceModel):
    schema_id: str
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    config: (
        EvidenceRunSettingsReference
        | RawAndStateSettingsReference
        | FiveRoleSettingsReference
        | SourceToolSettingsReference
        | ModelBenchmarkSettingsReference
        | CampaignSettingsReference
        | FixedRoleSettingsReference
    )
    retry_of_run_id: StableId | None
    trace_status: Literal["open", "sealed"]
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
        except SourceCopyError as exc:
            violation = exc.violations[0]
            raise TraceValidationError(TRACE_RESULT_MISMATCH, violation.loc) from None
        if find_json_value_problem(document) is not None:
            raise TraceValidationError(INVALID_JSON)
        if not isinstance(document, Mapping):
            raise TraceValidationError(INVALID_JSON)
        try:
            return handler(document)
        except ValidationError as exc:
            raise pydantic_rejection(exc) from None

    @model_validator(mode="after")
    def _inspect_lifecycle(self) -> Self:
        from incident_platform.tracing.validation import validate_lifecycle

        validate_lifecycle(self)
        return self


class BasicRunTrace(_TraceRecord):
    schema_id: Literal["basic_run_trace"]
    config: EvidenceRunSettingsReference


class RawAndStateTrace(_TraceRecord):
    schema_id: Literal["raw_and_state_trace"]
    config: RawAndStateSettingsReference


class FiveRoleTrace(_TraceRecord):
    schema_id: Literal["role_run_trace"]
    config: FiveRoleSettingsReference


class SourceToolTrace(_TraceRecord):
    schema_id: Literal["tool_run_trace"]
    config: SourceToolSettingsReference


class ModelBenchmarkTrace(_TraceRecord):
    schema_id: Literal["model_test_trace"]
    config: ModelBenchmarkSettingsReference


class CampaignTrace(_TraceRecord):
    """Record actions against the checked run settings and source inputs."""

    schema_id: Literal["comparison_trace"]
    config: CampaignSettingsReference


class FixedRoleTrace(_TraceRecord):
    """Record a saved fixed-role profile outside an experiment campaign."""

    schema_id: Literal["fixed_role_trace"]
    config: FixedRoleSettingsReference
