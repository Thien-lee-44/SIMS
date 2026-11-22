"""Run metadata of the B1 DEV pilot (experiment contract §5, issue #78).

`ExperimentConfig`, `RunRecord` and `ExportManifest` follow the logical field names of
docs/plans/b1-b4-experiment-contract.md §5.2–§5.5. They and the per-run `TraceRecord` are
stored as independent JSON artifacts, so each carries its registered schema envelope
(PLAN-04 §2.1, §2.2) and is read back only through an exact-version reader (§2.3). The
derived digests (`config_hash`, `shared_factors_fingerprint`, `event_sequence_identity`)
are recorded as unavailable with a reason until they are computed, never invented.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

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

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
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
from incident_platform.scenario.model import EvidenceVariant

# Registered artifact families of the B1 DEV pilot export (PLAN-04 §2.2) and the exact
# versions this code reads and writes.
EXPERIMENT_CONFIG_SCHEMA_ID: Final = "experiment_config"
RUN_RECORD_SCHEMA_ID: Final = "run_record"
EXPORT_MANIFEST_SCHEMA_ID: Final = "export_manifest"
TRACE_RECORD_SCHEMA_ID: Final = "trace_record"
RECORD_SCHEMA_VERSION: Final = "1.0.0"
SUPPORTED_RECORD_SCHEMA_VERSIONS = frozenset({RECORD_SCHEMA_VERSION})
RecordSchemaVersion = Literal["1.0.0"]

Sha256Hex = Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
# Relative POSIX paths inside one export directory. Every segment starts and ends with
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


ExecutionStatus = Literal["completed", "failed", "timeout", "cancelled"]
FailureClass = Literal[
    "scenario_failed",  # the scenario could not be loaded or replayed into ingestion
    "inference_rejected",  # the inference port rejected the request or the response
    "provider_error",  # the provider or adapter failed
    "timeout",  # the inference call exceeded its deadline
    "invalid_output",  # the completion failed the structured-output validator
    "cancelled",  # the attempt's task was cancelled
    "runner_error",  # the runner itself failed; recorded, then the error propagates
]
# The runner re-raises cancellation and its own failures after recording them, so no
# retry can follow those attempts; a policy may not claim it (review of #87).
UNRETRYABLE_FAILURE_CLASSES: frozenset[FailureClass] = frozenset({"cancelled", "runner_error"})
SeedSupport = Literal["supported", "unsupported", "provider_managed", "not_requested", "unknown"]
DeclaredSeedSupport = Literal["supported", "unsupported", "provider_managed", "unknown"]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


def _violation(code: str, loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(code, loc, message)


class DerivedIdentity(_FrozenModel):
    """A digest the contract requires (PLAN-04 §4.3) that this build does not compute.

    Only the unavailable form exists in `@1.0.0` (review of #87). A computed digest must
    also record `hash_algorithm` and `canonicalization_id` and be recomputed from its
    retained projection wherever it is trusted (PLAN-04 §4.1, ADR 0008), so the computed
    form arrives with that implementation as a reviewed schema change; until then no
    caller-supplied digest can enter a record.
    """

    value: None
    status: Literal["unavailable"]
    reason: NonBlankText

    @classmethod
    def unavailable(cls, reason: str) -> "DerivedIdentity":
        return cls(value=None, status="unavailable", reason=reason)


class FactorReference(_FrozenModel):
    """A shared factor's controlled identity, or why it has none in this batch (§2.2)."""

    status: Literal["resolved", "not_applicable", "unresolved"]
    identity: StableId | None
    version: StableId | None
    reason: NonBlankText | None

    @model_validator(mode="after")
    def _status_is_explained(self) -> Self:
        identified = (self.identity, self.version)
        if self.status == "resolved":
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
        return cls(status="resolved", identity=identity, version=version, reason=None)

    @classmethod
    def not_applicable(cls, reason: str) -> "FactorReference":
        return cls(status="not_applicable", identity=None, version=None, reason=reason)

    @classmethod
    def unresolved(cls, reason: str) -> "FactorReference":
        return cls(status="unresolved", identity=None, version=None, reason=reason)


class RetryPolicy(_FrozenModel):
    """Frozen per batch (§4.6): a retry is a new run linked to the attempt it retries."""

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


class InferenceFactor(_FrozenModel):
    settings: GenerationSettings
    timeout_ms: PositiveInt
    retry: RetryPolicy
    # The port's application-owned limits decide whether a call completes or is
    # rejected, so they are part of the frozen configuration (ADR 0008, review of #87).
    limits: InferenceLimits


class CommonFactors(_FrozenModel):
    """Comparison-invariant factors (§2, §5.2), recorded as values, not only digests."""

    model: ModelIdentity
    inference: InferenceFactor
    tool_registry: FactorReference
    sop: FactorReference
    digital_twin: FactorReference
    output: FactorReference
    validator: FactorReference
    evaluation: FactorReference


class ScenarioFactor(_FrozenModel):
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    event_sequence_identity: DerivedIdentity


class RandomnessFactor(_FrozenModel):
    """The declared seed policy, seed support and this repetition's requested seed (§5.2).

    `declared_seed_support` is what the batch declares before running (from the
    approved provider policy, #76); each RunRecord reports what the provider did.
    """

    seed_policy: StableId
    declared_seed_support: DeclaredSeedSupport
    requested_seed: NonNegativeInt | None

    @model_validator(mode="after")
    def _no_seed_for_unsupported_providers(self) -> Self:
        if self.declared_seed_support == "unsupported" and self.requested_seed is not None:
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


class ConfigurationSpecific(_FrozenModel):
    """B1: one agent over the normalized evidence sequence (§3.1)."""

    reasoning_input: Literal["normalized_evidence_sequence"]
    agent: Literal["b1-single-agent"]
    orchestration: Literal["single_agent"]
    prompt: PromptReference


class ExperimentConfig(_FrozenModel):
    """Frozen inputs of one planned run: one scenario instance and repetition (§5.2).

    Retries of that run reuse this configuration; a retry is a new RunRecord.
    """

    schema_id: Literal["experiment_config"]
    schema_version: RecordSchemaVersion
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["dev_pilot"]
    configuration: Literal["B1"]
    repetition_index: PositiveInt
    common_factors: CommonFactors
    scenario: ScenarioFactor
    randomness: RandomnessFactor
    configuration_specific: ConfigurationSpecific
    config_hash: DerivedIdentity
    shared_factors_fingerprint: DerivedIdentity

    @model_validator(mode="after")
    def _seed_has_one_source(self) -> Self:
        # The seed is a per-repetition randomness value (§5.4), not a shared setting.
        if self.common_factors.inference.settings.seed is not None:
            raise_violations(
                [
                    _violation(
                        "SHARED_SEED",
                        ("common_factors", "inference", "settings", "seed"),
                        "the requested seed belongs to randomness, not shared settings",
                    )
                ]
            )
        return self


class CostMeasurement(_FrozenModel):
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


class RunUsage(_FrozenModel):
    """Counts the runner measured and values the provider reported (§5.3).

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


class ArtifactRefs(_FrozenModel):
    """Export-relative paths; a path is null when the attempt produced no such artifact.

    `trace` is the run's `trace_record` (scenario replay, the B1 input as sent and every
    inference call); `raw_output` is the provider's completion text, byte for byte.
    """

    raw_output: ArtifactPath | None
    validated_output: ArtifactPath | None
    trace: ArtifactPath


class RunRecord(_FrozenModel):
    """One executed attempt, including a failed, timed-out or cancelled one (§5.3)."""

    schema_id: Literal["run_record"]
    schema_version: RecordSchemaVersion
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1"]
    config_hash: DerivedIdentity
    shared_factors_fingerprint: DerivedIdentity
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
    seed: NonNegativeInt | None
    seed_support: SeedSupport
    trace_id: StableId
    incident_id: StableId
    started_at: UtcTimestamp
    finished_at: UtcTimestamp
    duration_ms: NonNegativeInt
    execution_status: ExecutionStatus
    terminal_outcome: StableId | None
    failure_class: FailureClass | None
    # Structured codes and fields only: never exception messages or provider text (ADR 0004 §6).
    failure_details: dict[str, JsonValue] | None
    retry_of_run_id: StableId | None
    artifact_refs: ArtifactRefs
    usage: RunUsage

    @model_validator(mode="after")
    def _outcome_is_consistent(self) -> Self:
        violations: list[ContractViolation] = []
        completed = self.execution_status == "completed"
        if completed == (self.failure_class is not None):
            violations.append(
                _violation(
                    "STATUS_FAILURE_MISMATCH",
                    ("failure_class",),
                    "exactly a non-completed attempt has a failure class (§5.3)",
                )
            )
        expected_status = {"timeout": "timeout", "cancelled": "cancelled"}
        if (
            self.failure_class is not None
            and expected_status.get(self.failure_class, "failed") != self.execution_status
        ):
            violations.append(
                _violation(
                    "STATUS_FAILURE_MISMATCH",
                    ("execution_status",),
                    f"failure class {self.failure_class} cannot end as {self.execution_status}",
                )
            )
        if (self.failure_class is None) != (self.failure_details is None):
            violations.append(
                _violation(
                    "FAILURE_DETAILS_MISMATCH",
                    ("failure_details",),
                    "failure details accompany exactly a failure class",
                )
            )
        if completed == (self.terminal_outcome is None):
            violations.append(
                _violation(
                    "TERMINAL_OUTCOME_MISMATCH",
                    ("terminal_outcome",),
                    "exactly a completed attempt has a terminal outcome (§5.3)",
                )
            )
        # §5.3: the effective seed when supported; an unsupported seed is not fabricated.
        if self.seed is not None and self.seed_support != "supported":
            violations.append(
                _violation(
                    "UNSUPPORTED_SEED_RECORDED",
                    ("seed",),
                    "a seed is recorded only when the provider applied it",
                )
            )
        if self.retry_of_run_id == self.run_id:
            violations.append(
                _violation("SELF_RETRY", ("retry_of_run_id",), "a run cannot retry itself")
            )
        raise_violations(violations)
        return self


class ArtifactEntry(_FrozenModel):
    path: ArtifactPath
    sha256: Sha256Hex


class MissingRun(_FrozenModel):
    config_id: StableId
    reason: NonBlankText


class ExportManifest(_FrozenModel):
    """Every planned, executed and failed attempt of one batch export (§5.5)."""

    schema_id: Literal["export_manifest"]
    schema_version: RecordSchemaVersion
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["dev_pilot"]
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


class TraceRecord(_FrozenModel):
    """What one attempt did, stored as `runs/<run_id>/trace.json` (PLAN-04 `trace_record`).

    `scenario_run` is the scenario runner's record of the replay into ingestion;
    `reasoning_input` is the B1 request exactly as sent, or null when inference never
    started; `calls` holds every inference result, including rejected ones.
    """

    schema_id: Literal["trace_record"]
    schema_version: RecordSchemaVersion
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


def _parse[M: BaseModel](model: type[M], schema_id: str, artifact: object) -> M:
    """The exact-version reader every family shares (PLAN-04 §2.3): envelope first,
    then the domain fields. Envelope problems raise `EnvelopeError`."""
    if not isinstance(artifact, Mapping):
        raise ExperimentRecordError(
            schema_id, (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(artifact, schema_id, SUPPORTED_RECORD_SCHEMA_VERSIONS)
    try:
        return model.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError(schema_id, tuple(violations_from_pydantic(exc))) from exc


def parse_experiment_config(artifact: object) -> ExperimentConfig:
    return _parse(ExperimentConfig, EXPERIMENT_CONFIG_SCHEMA_ID, artifact)


def parse_run_record(artifact: object) -> RunRecord:
    return _parse(RunRecord, RUN_RECORD_SCHEMA_ID, artifact)


def parse_export_manifest(artifact: object) -> ExportManifest:
    return _parse(ExportManifest, EXPORT_MANIFEST_SCHEMA_ID, artifact)


def parse_trace_record(artifact: object) -> TraceRecord:
    return _parse(TraceRecord, TRACE_RECORD_SCHEMA_ID, artifact)


def load_experiment_config_json(raw: str | bytes) -> ExperimentConfig:
    return parse_experiment_config(strict_json_loads(raw))


def load_run_record_json(raw: str | bytes) -> RunRecord:
    return parse_run_record(strict_json_loads(raw))


def load_export_manifest_json(raw: str | bytes) -> ExportManifest:
    return parse_export_manifest(strict_json_loads(raw))


def load_trace_record_json(raw: str | bytes) -> TraceRecord:
    return parse_trace_record(strict_json_loads(raw))
