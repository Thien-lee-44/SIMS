"""Define the saved settings and results of the first B1 runs."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictStr,
    StringConstraints,
    ValidationError,
    model_validator,
)

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    Measurement,
    ModelIdentity,
    NonBlankText,
    NonNegativeInt,
    PositiveInt,
    PromptReference,
    RunContext,
)
from incident_platform.output.model import OutputKind

EVIDENCE_CHECK_BATCH: Final = "evidence_check"
EvidenceBatchKind = Literal["evidence_check"]
EVIDENCE_RUN_MANIFEST_KIND: Final = "evidence_run_manifest"
ACTION_TRACE_KIND: Final = "action_trace"

SingleAgentWithSources = Literal["single_agent_with_sources"]
FixedRolesWithSources = Literal["fixed_roles_with_sources"]
SingleAgentWithTools = Literal["single_agent_with_tools"]
SourceRunMethod = SingleAgentWithSources | FixedRolesWithSources

SINGLE_AGENT_WITH_SOURCES: Final = get_args(SingleAgentWithSources)[0]
FIXED_ROLES_WITH_SOURCES: Final = get_args(FixedRolesWithSources)[0]
SINGLE_AGENT_WITH_TOOLS: Final = get_args(SingleAgentWithTools)[0]

Sha256Hex = Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
# Relative paths inside one export directory. Every segment starts and ends with
# a letter or digit, so absolute paths, "." / ".." steps and ":" cannot match.
_PATH_SEGMENT = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
ArtifactPath = Annotated[
    StrictStr,
    StringConstraints(max_length=512, pattern=rf"^{_PATH_SEGMENT}(?:/{_PATH_SEGMENT})*$"),
]

def path_safe_id(value: str) -> str:
    """IDs become export path segments; ":" (allowed in a StableId) is not portable."""
    if ":" in value:
        raise ValueError(f"{value!r} cannot be used in an export path")
    return value


SavedRunStructure = Literal["saved_run_structure"]
SAVED_RUN_STRUCTURE: Final = get_args(SavedRunStructure)[0]


RUN_COMPLETED: Final = "completed"
RUN_FAILED: Final = "failed"
RUN_CANCELLED: Final = "cancelled"
RUN_TIMED_OUT: Final = "timeout"
RUN_UNRESOLVED: Final = "unresolved"
NO_STATE_TO_SAVE: Final = "not_applicable"
STATE_NOT_SAVED: Final = "not_started"
STATE_SAVED: Final = "confirmed_durable"
STATE_SAVE_UNCONFIRMED: Final = "unresolved"


ExecutionStatus = Literal["completed", "failed", "timeout", "cancelled"]
RUN_FAILURE_TIMEOUT: Final = "timeout"


RUN_FAILURE_CANCELLED: Final = "cancelled"


FailureClass = Literal[
    "scenario_failed",  # the scenario could not be loaded or replayed into ingestion
    "inference_rejected",  # the inference port rejected the request or the response
    "provider_error",  # the provider or adapter failed
    "timeout",  # the inference call exceeded its deadline
    "invalid_output",  # the completion failed the structured-output validator
    "cancelled",  # the attempt's task was cancelled
    "runner_error",  # the runner itself failed; recorded, then the error propagates
]
# The runner records and re-raises cancellations and run failures, so no
# retry can follow those attempts; a policy may not claim it (review of #87).
UNRETRYABLE_FAILURE_CLASSES: frozenset[FailureClass] = frozenset({RUN_FAILURE_CANCELLED, "runner_error"})
SEED_SUPPORTED: Final = "supported"
SEED_UNSUPPORTED: Final = "unsupported"
SEED_UNKNOWN: Final = "unknown"


SEED_PROVIDER_MANAGED: Final = "provider_managed"
SEED_NOT_REQUESTED: Final = "not_requested"


SeedSupport = Literal["supported", "unsupported", "provider_managed", "not_requested", "unknown"]
DeclaredSeedSupport = Literal["supported", "unsupported", "provider_managed", "unknown"]


SCENARIO_FACTOR_MISMATCH: Final = "SCENARIO_FACTOR_MISMATCH"
SEED_POLICY_MISMATCH: Final = "SEED_POLICY_MISMATCH"
UNSUPPORTED_SEED_RECORDED: Final = "UNSUPPORTED_SEED_RECORDED"
SHARED_SEED: Final = "SHARED_SEED"
STATUS_FAILURE_MISMATCH: Final = "STATUS_FAILURE_MISMATCH"
FAILURE_DETAILS_MISMATCH: Final = "FAILURE_DETAILS_MISMATCH"
FINAL_OUTCOME_MISMATCH: Final = "FINAL_OUTCOME_MISMATCH"
SELF_RETRY: Final = "SELF_RETRY"


class _RunData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


def _violation(code: str, loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(code, loc, message)


class MissingHash(_RunData):
    """Record why a hash is unavailable."""

    value: None
    status: Literal["unavailable"]
    reason: NonBlankText

    @classmethod
    def unavailable(cls, reason: str) -> "MissingHash":
        return cls(value=None, status="unavailable", reason=reason)


FACTOR_RESOLVED: Final = "resolved"
FACTOR_NOT_USED: Final = "not_applicable"
FACTOR_IDENTITY_MISSING: Final = "unresolved"


class FactorReference(_RunData):
    """A shared factor's controlled identity, or why it has none in this batch."""

    status: Literal["resolved", "not_applicable", "unresolved"]
    identity: StableId | None
    version: StableId | None
    reason: NonBlankText | None

    @model_validator(mode="after")
    def _status_is_explained(self) -> Self:
        identified = (self.identity, self.version)
        if self.status == FACTOR_RESOLVED:
            consistent = None not in identified and self.reason is None
        else:
            consistent = identified == (None, None) and self.reason is not None
        if not consistent:
            raise_violations(
                [
                    _violation(
                        "INVALID_FACTOR_REFERENCE",
                        ("status",),
                        "a resolved factor has an identity and version; any other, a reason",
                    )
                ]
            )
        return self

    @classmethod
    def resolved(cls, identity: str, version: str) -> "FactorReference":
        return cls(status=FACTOR_RESOLVED, identity=identity, version=version, reason=None)

    @classmethod
    def not_applicable(cls, reason: str) -> "FactorReference":
        return cls(status=FACTOR_NOT_USED, identity=None, version=None, reason=reason)

    @classmethod
    def unresolved(cls, reason: str) -> "FactorReference":
        return cls(status=FACTOR_IDENTITY_MISSING, identity=None, version=None, reason=reason)


class RetryPolicy(_RunData):
    """Use the same retry rules for the whole batch.

    Each retry has a new run ID and links to its previous attempt.
    """

    policy_version: StableId
    max_attempts: Annotated[PositiveInt, Field(le=10)]
    retry_on: Annotated[tuple[FailureClass, ...], Field(max_length=5)]

    @model_validator(mode="after")
    def _retry_classes_are_unique(self) -> Self:
        violations: list[ContractViolation] = []
        if len(set(self.retry_on)) != len(self.retry_on):
            violations.append(
                _violation("DUPLICATE_RETRY_CLASS", ("retry_on",), "list each class once")
            )
        violations.extend(
            _violation(
                "UNRETRYABLE_FAILURE_CLASS",
                ("retry_on", index),
                f"the runner never retries {failure_class}",
            )
            for index, failure_class in enumerate(self.retry_on)
            if failure_class in UNRETRYABLE_FAILURE_CLASSES
        )
        raise_violations(violations)
        return self


class InferenceFactor(_RunData):
    settings: GenerationSettings
    timeout_ms: PositiveInt
    retry: RetryPolicy
    # Save the limits that the inference port used to accept or reject calls.
    limits: InferenceLimits


class CommonFactors(_RunData):
    """Comparison-invariant factors, recorded as values, not only digests."""

    model: ModelIdentity
    inference: InferenceFactor
    tool_registry: FactorReference
    sop: FactorReference
    digital_twin: FactorReference
    output: OutputKind
    validator: FactorReference
    evaluation: FactorReference


class RandomnessFactor(_RunData):
    """The declared seed policy, seed support and this repetition's requested seed.

    `declared_seed_support` is what the batch declares before running (from the
    approved provider policy, #76); each RunRecord reports what the provider did.
    """

    seed_policy: StableId
    declared_seed_support: DeclaredSeedSupport
    requested_seed: NonNegativeInt | None

    @model_validator(mode="after")
    def _no_seed_for_unsupported_providers(self) -> Self:
        if self.declared_seed_support == SEED_UNSUPPORTED and self.requested_seed is not None:
            raise_violations(
                [
                    _violation(
                        "SEED_NOT_SUPPORTED",
                        ("requested_seed",),
                        "a batch that declares no seed support cannot request a seed",
                    )
                ]
            )
        return self


class ConfigurationSpecific(_RunData):
    """B1: one agent over the normalized evidence sequence."""

    reasoning_input: Literal["normalized_evidence_sequence"]
    agent: Literal["b1-single-agent"]
    orchestration: Literal["single_agent"]
    prompt: PromptReference


class CostMeasurement(_RunData):
    """A provider-reported charge as an exact decimal string, or why it is unavailable."""

    amount: Annotated[StrictStr, StringConstraints(pattern=r"^(0|[1-9][0-9]*)(\.[0-9]+)?$")] | None
    currency: Annotated[StrictStr, StringConstraints(pattern=r"^[A-Z]{3}$")] | None
    availability: Literal["reported", "unavailable"]
    reason: NonBlankText | None

    @model_validator(mode="after")
    def _value_matches_availability(self) -> Self:
        values = (self.amount, self.currency)
        if self.availability == "reported":
            consistent = None not in values and self.reason is None
        else:
            consistent = values == (None, None) and self.reason is not None
        if not consistent:
            raise_violations(
                [
                    _violation(
                        "INVALID_COST_MEASUREMENT",
                        ("availability",),
                        "a reported cost has an amount and currency; an unavailable one a reason",
                    )
                ]
            )
        return self

    @classmethod
    def unavailable(cls, reason: str) -> "CostMeasurement":
        return cls(amount=None, currency=None, availability="unavailable", reason=reason)


class RunUsage(_RunData):
    """Counts the runner measured and values the provider reported.

    A measured zero is a value; an unavailable measurement is null with a reason.
    """

    agent_calls: Measurement
    llm_calls: Measurement
    tool_calls: Measurement
    retrieval_calls: Measurement
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement
    provider_cost: CostMeasurement


class ArtifactRefs(_RunData):
    """Export-relative paths; a path is null when the attempt produced no such artifact.

    The trace records the case reports, the model input and each call. The raw output
    keeps the provider's exact reply.
    """

    raw_output: ArtifactPath | None
    validated_output: ArtifactPath | None
    trace: ArtifactPath


class ArtifactEntry(_RunData):
    path: ArtifactPath
    sha256: Sha256Hex


class MissingRun(_RunData):
    config_id: StableId
    reason: NonBlankText


class EvidenceRunManifest(_RunData):
    """Every planned, executed and failed attempt of one batch export."""

    schema_id: Literal["evidence_run_manifest"]
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: EvidenceBatchKind
    created_at: UtcTimestamp
    planned_run_count: NonNegativeInt
    config_refs: Annotated[tuple[ArtifactPath, ...], Field(min_length=1)]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]

    @model_validator(mode="after")
    def _entries_are_unique(self) -> Self:
        violations: list[ContractViolation] = []
        for location, values in (
            ("config_refs", list(self.config_refs)),
            ("runs", list(self.runs)),
            ("artifact_index", [entry.path for entry in self.artifact_index]),
            ("missing_or_unexecuted", [entry.config_id for entry in self.missing_or_unexecuted]),
        ):
            if len(set(values)) != len(values):
                violations.append(
                    _violation("DUPLICATE_MANIFEST_ENTRY", (location,), f"{location} repeats")
                )
        raise_violations(violations)
        return self


class TraceRecord(_RunData):
    """Save the delivered scenario events, the B1 request and observed model results."""

    schema_id: Literal["action_trace"]
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    scenario_run: dict[str, JsonValue]
    reasoning_input: InferenceRequest | None
    calls: tuple[InferenceResult, ...]

    @model_validator(mode="after")
    def _calls_belong_to_the_run(self) -> Self:
        expected = (self.run_id, self.trace_id, self.incident_id)
        located: list[tuple[tuple[str | int, ...], RunContext]] = [
            (("calls", index, "context"), call.context) for index, call in enumerate(self.calls)
        ]
        if self.reasoning_input is not None:
            located.insert(0, (("reasoning_input", "context"), self.reasoning_input.context))
        raise_violations(
            [
                _violation(
                    "TRACE_CONTEXT_MISMATCH",
                    loc,
                    "every request and call carries this run's run, trace and incident IDs",
                )
                for loc, context in located
                if (context.run_id, context.trace_id, context.incident_id) != expected
            ]
        )
        return self


class ExperimentRecordError(ArtifactRejectedError):
    """A stored experiment artifact is not a valid instance of its registered family."""

    def __init__(self, schema_id: str, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} {schema_id} violation(s)")
        self.schema_id = schema_id
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": self.schema_id,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_saved_run_data[M: BaseModel](model: type[M], schema_id: str, artifact: object) -> M:
    if not isinstance(artifact, Mapping):
        raise ExperimentRecordError(
            schema_id, (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    try:
        return model.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError(schema_id, tuple(violations_from_pydantic(exc))) from exc


def parse_evidence_run_manifest(artifact: object) -> EvidenceRunManifest:
    return parse_saved_run_data(EvidenceRunManifest, EVIDENCE_RUN_MANIFEST_KIND, artifact)


def parse_trace_record(artifact: object) -> TraceRecord:
    return parse_saved_run_data(TraceRecord, ACTION_TRACE_KIND, artifact)


def load_evidence_run_manifest_json(raw: str | bytes) -> EvidenceRunManifest:
    return parse_evidence_run_manifest(strict_json_loads(raw))


def load_trace_record_json(raw: str | bytes) -> TraceRecord:
    return parse_trace_record(strict_json_loads(raw))
