"""Exact config/run v3 adds the declared B2 representation; v1/v2 remain immutable."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.pilot_records import (
    SHARED_FACTORS_PROJECTION_ID,
    CommonFactorsV2,
    DerivedIdentityV2,
    ScenarioFactorV2,
    _projection_violation,
)
from incident_platform.experiments.records import (
    EXPERIMENT_CONFIG_SCHEMA_ID,
    RUN_RECORD_SCHEMA_ID,
    ArtifactRefs,
    ConfigurationSpecific,
    DerivedIdentity,
    ExecutionStatus,
    ExperimentRecordError,
    FailureClass,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt, PromptReference
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.state.assembly import create_initial_incident_state
from incident_platform.state.binding import StateBinding
from incident_platform.state.model import (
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

V3_RECORD_SCHEMA_VERSION: Final = "3.0.0"
EXPERIMENT_CONFIG_V3_PROJECTION_ID: Final = "experiment-config-r3"
B2_PROJECTION_VERSION: Final = "b2-current-state-evidence-r1"


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ConfigHashV3(_FrozenModel):
    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["experiment-config-r3"]


ConfigIdentityV3 = Annotated[ConfigHashV3 | DerivedIdentity, Field(discriminator="status")]


class InitialStateDeclarations(_FrozenModel):
    """Explicit source-free initial declarations; identities come from the fresh attempt."""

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
    def _empty_evidence_boundary(self) -> Self:
        if (
            any(h.evidence_refs or h.assessment != "unknown" for h in self.hypotheses)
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
                        "INVALID_B2_INITIAL_STATE",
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


class B2ConfigurationSpecific(_FrozenModel):
    reasoning_input: Literal["canonical_incident_state"]
    projection_version: Literal["b2-current-state-evidence-r1"]
    agent: Literal["b2-single-agent"]
    orchestration: Literal["single_agent"]
    prompt: PromptReference
    initial_state_declarations: InitialStateDeclarations


SpecificV3 = Annotated[
    ConfigurationSpecific | B2ConfigurationSpecific, Field(discriminator="reasoning_input")
]


class ExperimentConfigV3(_FrozenModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["3.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    configuration: Literal["B1", "B2"]
    repetition_index: PositiveInt
    common_factors: CommonFactorsV2
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: SpecificV3
    config_hash: ConfigIdentityV3
    shared_factors_fingerprint: DerivedIdentityV2

    @model_validator(mode="after")
    def _identity_and_seed_boundaries(self) -> Self:
        violations = _projection_violation(
            self.shared_factors_fingerprint,
            SHARED_FACTORS_PROJECTION_ID,
            ("shared_factors_fingerprint",),
        )
        is_b2 = isinstance(self.configuration_specific, B2ConfigurationSpecific)
        if (self.configuration == "B2") != is_b2:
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
                    "SHARED_SEED",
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
                    "SEED_POLICY_MISMATCH",
                    ("common_factors", "inference", "seed_policy"),
                    "common and randomness seed policies must agree",
                )
            )
        raise_violations(violations)
        return self


class RunRecordV3(_FrozenModel):
    schema_id: Literal["run_record"]
    schema_version: Literal["3.0.0"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2"]
    config_hash: ConfigIdentityV3
    shared_factors_fingerprint: DerivedIdentityV2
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
    failure_details: dict[str, JsonValue] | None
    retry_of_run_id: StableId | None
    artifact_refs: ArtifactRefs
    usage: RunUsage
    final_state: StateBinding | None

    @model_validator(mode="after")
    def _outcome_and_identities(self) -> Self:
        violations = _projection_violation(
            self.shared_factors_fingerprint,
            SHARED_FACTORS_PROJECTION_ID,
            ("shared_factors_fingerprint",),
        )
        if (self.configuration == "B2") != (self.final_state is not None):
            violations.append(
                ContractViolation(
                    "STATE_BINDING_REQUIRED",
                    ("final_state",),
                    "exactly B2 records the retained final State identity",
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
        completed = self.execution_status == "completed"
        if completed == (self.failure_class is not None):
            violations.append(
                ContractViolation(
                    "STATUS_FAILURE_MISMATCH",
                    ("failure_class",),
                    "exactly a non-completed attempt has a failure class",
                )
            )
        expected_status = {"timeout": "timeout", "cancelled": "cancelled"}
        if (
            self.failure_class is not None
            and expected_status.get(self.failure_class, "failed") != self.execution_status
        ):
            violations.append(
                ContractViolation(
                    "STATUS_FAILURE_MISMATCH",
                    ("execution_status",),
                    "execution status must agree with its failure class",
                )
            )
        if (self.failure_class is None) != (self.failure_details is None):
            violations.append(
                ContractViolation(
                    "FAILURE_DETAILS_MISMATCH",
                    ("failure_details",),
                    "failure details accompany exactly a failure class",
                )
            )
        if completed == (self.terminal_outcome is None):
            violations.append(
                ContractViolation(
                    "TERMINAL_OUTCOME_MISMATCH",
                    ("terminal_outcome",),
                    "exactly a completed attempt has a terminal outcome",
                )
            )
        if self.seed is not None and self.seed_support != "supported":
            violations.append(
                ContractViolation(
                    "UNSUPPORTED_SEED_RECORDED",
                    ("seed",),
                    "a seed is recorded only when the provider applied it",
                )
            )
        if self.retry_of_run_id == self.run_id:
            violations.append(
                ContractViolation("SELF_RETRY", ("retry_of_run_id",), "a run cannot retry itself")
            )
        raise_violations(violations)
        return self


def _parse[M: BaseModel](model: type[M], schema_id: str, artifact: object) -> M:
    if not isinstance(artifact, Mapping):
        raise ExperimentRecordError(
            schema_id, (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(artifact, schema_id, frozenset({V3_RECORD_SCHEMA_VERSION}))
    try:
        return model.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError(schema_id, tuple(violations_from_pydantic(exc))) from exc


def parse_experiment_config_v3(artifact: object) -> ExperimentConfigV3:
    return _parse(ExperimentConfigV3, EXPERIMENT_CONFIG_SCHEMA_ID, artifact)


def parse_run_record_v3(artifact: object) -> RunRecordV3:
    return _parse(RunRecordV3, RUN_RECORD_SCHEMA_ID, artifact)


def load_experiment_config_v3_json(raw: str | bytes) -> ExperimentConfigV3:
    return parse_experiment_config_v3(strict_json_loads(raw))


def load_run_record_v3_json(raw: str | bytes) -> RunRecordV3:
    return parse_run_record_v3(strict_json_loads(raw))


def dump_experiment_config_v3(config: ExperimentConfigV3) -> dict[str, JsonValue]:
    validated = parse_experiment_config_v3(
        detached_model(config, EXPERIMENT_CONFIG_SCHEMA_ID, ExperimentConfigV3)
    )
    return validated.model_dump(mode="json", exclude_unset=True)


def dump_run_record_v3(record: RunRecordV3) -> dict[str, JsonValue]:
    validated = parse_run_record_v3(detached_model(record, RUN_RECORD_SCHEMA_ID, RunRecordV3))
    return validated.model_dump(mode="json", exclude_unset=True)
