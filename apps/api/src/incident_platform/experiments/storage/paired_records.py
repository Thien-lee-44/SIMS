"""Read saved records from the raw and state comparison."""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from incident_platform.contracts.artifact_references import JsonFormat, Sha256Algorithm
from incident_platform.contracts.baselines import B2
from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_SHARED_SETTINGS_HASH_RULE,
    EvidenceCaseSettings,
    EvidenceRunFactors,
    SavedHashIdentity,
    check_saved_hash_rule,
)
from incident_platform.experiments.storage.run_records import (
    FAILURE_DETAILS_MISMATCH,
    FINAL_OUTCOME_MISMATCH,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    SEED_POLICY_MISMATCH,
    SEED_SUPPORTED,
    SELF_RETRY,
    SHARED_SEED,
    STATUS_FAILURE_MISMATCH,
    UNSUPPORTED_SEED_RECORDED,
    ArtifactRefs,
    ConfigurationSpecific,
    ExecutionStatus,
    FailureClass,
    MissingHash,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
    parse_saved_run_data,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.state.assembly import create_initial_incident_state
from incident_platform.state.binding import StateBinding
from incident_platform.state.change_error_codes import INVALID_SESSION_START_STATE
from incident_platform.state.model import (
    HYPOTHESIS_UNASSESSED,
    Conflict,
    DigitalTwinContextReference,
    Hypothesis,
    IncidentState,
    MandatoryMissingInformation,
    PlanStep,
    RecommendationVerification,
    RiskSeverity,
    RoutingMetadata,
    SopApplicability,
    _append_duplicate_id_violations,
)

RAW_AND_STATE_RUN_SETTINGS_KIND: Final = "raw_and_state_run_settings"
RAW_AND_STATE_RUN_RECORD_KIND: Final = "raw_and_state_run_record"
RAW_AND_STATE_CONFIG_HASH_RULE: Final = "paired-run-settings"


class _RunData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class RawAndStateConfigHash(_RunData):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal["paired-run-settings"]


RawAndStateConfigIdentity = Annotated[RawAndStateConfigHash | MissingHash, Field(discriminator="status")]


class InitialStateDeclarations(_RunData):
    """Explicit source-free initial declarations; the new attempt supplies the IDs."""

    hypotheses: tuple[Hypothesis, ...]
    conflicts: tuple[Conflict, ...]
    mandatory_missing_information: tuple[MandatoryMissingInformation, ...]
    sop_applicability: tuple[SopApplicability, ...]
    digital_twin_context_refs: tuple[DigitalTwinContextReference, ...]
    current_plan: tuple[PlanStep, ...]
    recommendation_verification: RecommendationVerification | None
    risk_severity: RiskSeverity
    routing_metadata: RoutingMetadata

    @model_validator(mode="after")
    def _check_state_before_evidence(self) -> Self:
        if (
            any(h.evidence_refs or h.assessment != HYPOTHESIS_UNASSESSED for h in self.hypotheses)
            or self.conflicts
            or self.sop_applicability
            or self.digital_twin_context_refs
            or self.current_plan
            or self.recommendation_verification is not None
            or self.routing_metadata.retrieval_count
            or self.routing_metadata.replan_count
        ):
            raise_violations(
                [
                    ContractViolation(
                        INVALID_SESSION_START_STATE,
                        (),
                        "initial declarations cannot preload evidence, conclusions or unverified context",
                    )
                ]
            )
        violations: list[ContractViolation] = []
        _append_duplicate_id_violations(violations, self.hypotheses, "hypothesis_id", "hypotheses")
        _append_duplicate_id_violations(
            violations,
            self.mandatory_missing_information,
            "missing_information_id",
            "mandatory_missing_information",
        )
        raise_violations(violations)
        return self

    def build(self, run_id: str, incident_id: str) -> IncidentState:
        return create_initial_incident_state(
            run_id=run_id,
            incident_id=incident_id,
            evidence_refs=(),
            hypotheses=self.hypotheses,
            conflicts=self.conflicts,
            mandatory_missing_information=self.mandatory_missing_information,
            sop_applicability=self.sop_applicability,
            digital_twin_context_refs=self.digital_twin_context_refs,
            current_plan=self.current_plan,
            recommendation_verification=self.recommendation_verification,
            risk_severity=self.risk_severity,
            routing_metadata=self.routing_metadata,
        )


class B2ConfigurationSpecific(_RunData):
    reasoning_input: Literal["incident_state"]
    agent: Literal["b2-single-agent"]
    orchestration: Literal["single_agent"]
    prompt: PromptReference
    initial_state_declarations: InitialStateDeclarations


PairedRunSettings = Annotated[
    ConfigurationSpecific | B2ConfigurationSpecific, Field(discriminator="reasoning_input")
]


class RawAndStateRunSettings(_RunData):
    schema_id: Literal["raw_and_state_run_settings"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    configuration: Literal["B1", "B2"]
    repetition_index: PositiveInt
    common_factors: EvidenceRunFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: PairedRunSettings
    config_hash: RawAndStateConfigIdentity
    comparison_inputs_hash: SavedHashIdentity

    @model_validator(mode="after")
    def _check_hash_rules_and_seed(self) -> Self:
        violations = check_saved_hash_rule(
            self.comparison_inputs_hash,
            EVIDENCE_SHARED_SETTINGS_HASH_RULE,
            ("comparison_inputs_hash",),
        )
        is_b2 = isinstance(self.configuration_specific, B2ConfigurationSpecific)
        if (self.configuration == B2) != is_b2:
            violations.append(
                ContractViolation(
                    "CONFIGURATION_INPUT_MISMATCH",
                    ("configuration_specific",),
                    "configuration and input representation must agree",
                )
            )
        inference = self.common_factors.inference
        if inference.settings.seed is not None:
            violations.append(
                ContractViolation(
                    SHARED_SEED,
                    ("common_factors", "inference", "settings", "seed"),
                    "the requested seed belongs to randomness",
                )
            )
        if (
            inference.seed_policy is not None
            and inference.seed_policy != self.randomness.seed_policy
        ):
            violations.append(
                ContractViolation(
                    SEED_POLICY_MISMATCH,
                    ("common_factors", "inference", "seed_policy"),
                    "common and randomness seed policies must agree",
                )
            )
        raise_violations(violations)
        return self


class RawAndStateRunRecord(_RunData):
    schema_id: Literal["raw_and_state_run_record"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2"]
    config_hash: RawAndStateConfigIdentity
    comparison_inputs_hash: SavedHashIdentity
    scenario_id: StableId
    scenario_input_id: StableId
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
    final_outcome: StableId | None
    failure_class: FailureClass | None
    failure_details: dict[str, JsonValue] | None
    retry_of_run_id: StableId | None
    artifact_refs: ArtifactRefs
    usage: RunUsage
    final_state: StateBinding | None

    @model_validator(mode="after")
    def _outcome_and_identities(self) -> Self:
        violations = check_saved_hash_rule(
            self.comparison_inputs_hash,
            EVIDENCE_SHARED_SETTINGS_HASH_RULE,
            ("comparison_inputs_hash",),
        )
        if (self.configuration == B2) != (self.final_state is not None):
            violations.append(
                ContractViolation(
                    "STATE_BINDING_REQUIRED",
                    ("final_state",),
                    "exactly B2 records the saved final State identity",
                )
            )
        if self.final_state is not None and (
            self.final_state.run_id,
            self.final_state.incident_id,
        ) != (self.run_id, self.incident_id):
            violations.append(
                ContractViolation(
                    "STATE_BINDING_MISMATCH",
                    ("final_state",),
                    "State belongs to another attempt",
                )
            )
        completed = self.execution_status == RUN_COMPLETED
        if completed == (self.failure_class is not None):
            violations.append(
                ContractViolation(
                    STATUS_FAILURE_MISMATCH,
                    ("failure_class",),
                    "exactly a non-completed attempt has a failure class",
                )
            )
        expected_status = {RUN_FAILURE_TIMEOUT: RUN_TIMED_OUT, RUN_FAILURE_CANCELLED: RUN_CANCELLED}
        if (
            self.failure_class is not None
            and expected_status.get(self.failure_class, RUN_FAILED) != self.execution_status
        ):
            violations.append(
                ContractViolation(
                    STATUS_FAILURE_MISMATCH,
                    ("execution_status",),
                    "execution status must agree with its failure class",
                )
            )
        if (self.failure_class is None) != (self.failure_details is None):
            violations.append(
                ContractViolation(
                    FAILURE_DETAILS_MISMATCH,
                    ("failure_details",),
                    "failure details accompany exactly a failure class",
                )
            )
        if completed == (self.final_outcome is None):
            violations.append(
                ContractViolation(
                    FINAL_OUTCOME_MISMATCH,
                    ("final_outcome",),
                    "exactly a completed attempt has a final outcome",
                )
            )
        if self.seed is not None and self.seed_support != SEED_SUPPORTED:
            violations.append(
                ContractViolation(
                    UNSUPPORTED_SEED_RECORDED,
                    ("seed",),
                    "a seed is recorded only when the provider applied it",
                )
            )
        if self.retry_of_run_id == self.run_id:
            violations.append(
                ContractViolation(SELF_RETRY, ("retry_of_run_id",), "a run cannot retry itself")
            )
        raise_violations(violations)
        return self


def parse_raw_and_state_settings(artifact: object) -> RawAndStateRunSettings:
    return parse_saved_run_data(RawAndStateRunSettings, RAW_AND_STATE_RUN_SETTINGS_KIND, artifact)


def parse_raw_and_state_record(artifact: object) -> RawAndStateRunRecord:
    return parse_saved_run_data(RawAndStateRunRecord, RAW_AND_STATE_RUN_RECORD_KIND, artifact)


def load_raw_and_state_settings_json(raw: str | bytes) -> RawAndStateRunSettings:
    return parse_raw_and_state_settings(strict_json_loads(raw))


def load_raw_and_state_record_json(raw: str | bytes) -> RawAndStateRunRecord:
    return parse_raw_and_state_record(strict_json_loads(raw))


def dump_raw_and_state_settings(config: RawAndStateRunSettings) -> dict[str, JsonValue]:
    validated = parse_raw_and_state_settings(
        copy_model_fields(config, RAW_AND_STATE_RUN_SETTINGS_KIND, RawAndStateRunSettings)
    )
    return validated.model_dump(mode="json", exclude_unset=True)


def dump_raw_and_state_record(record: RawAndStateRunRecord) -> dict[str, JsonValue]:
    validated = parse_raw_and_state_record(copy_model_fields(record, RAW_AND_STATE_RUN_RECORD_KIND, RawAndStateRunRecord))
    return validated.model_dump(mode="json", exclude_unset=True)
