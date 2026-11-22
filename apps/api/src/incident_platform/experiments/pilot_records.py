"""Exact experiment_config/run_record@2.0.0 readers (ADR 0010).

Parsing validates an identity claim's shape, not the digest's truth. Only the pure
verification API in identities recomputes it against retained source inputs. The
legacy records module and runner/export producers remain exact v1 APIs.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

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
from incident_platform.experiments.records import (
    EXPERIMENT_CONFIG_SCHEMA_ID,
    RUN_RECORD_SCHEMA_ID,
    ArtifactRefs,
    CommonFactors,
    ConfigurationSpecific,
    DerivedIdentity,
    ExecutionStatus,
    ExperimentRecordError,
    FailureClass,
    InferenceFactor,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.scenario.model import EvidenceVariant

V2_RECORD_SCHEMA_VERSION: Final = "2.0.0"
SUPPORTED_V2_RECORD_SCHEMA_VERSIONS = frozenset({V2_RECORD_SCHEMA_VERSION})
EVENT_SEQUENCE_PROJECTION_ID: Final = "scenario-event-sequence-r1"
SHARED_FACTORS_PROJECTION_ID: Final = "shared-factors-r2"
EXPERIMENT_CONFIG_PROJECTION_ID: Final = "experiment-config-r2"
EXPERIMENT_HASH_ALGORITHM: Final = "sha-256"
EXPERIMENT_CANONICALIZATION_ID: Final = "plan04-jcs-rfc8785-v1"
ProjectionId = Literal["scenario-event-sequence-r1", "shared-factors-r2", "experiment-config-r2"]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ComputedIdentity(_FrozenModel):
    """A parsed claim; metadata is registered but the digest still needs verification."""

    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: ProjectionId


DerivedIdentityV2 = Annotated[ComputedIdentity | DerivedIdentity, Field(discriminator="status")]


def _projection_violation(
    identity: DerivedIdentityV2, expected: str, loc: tuple[str | int, ...]
) -> list[ContractViolation]:
    if isinstance(identity, ComputedIdentity) and identity.projection_id != expected:
        return [
            ContractViolation("IDENTITY_PROJECTION_MISMATCH", (*loc, "projection_id"), expected)
        ]
    return []


class ReplayFactor(_FrozenModel):
    origin_policy: Literal["fixed-utc-r1"]
    replay_origin: UtcTimestamp


class InferenceFactorV2(InferenceFactor):
    # Optional duplicate storage is accepted only when it agrees with randomness.
    seed_policy: StableId | None = None

    @model_validator(mode="after")
    def _no_null_seed_policy(self) -> Self:
        # Revalidation sees default None even when omitted. The original presence
        # set survives model revalidation; testing it preserves omission semantics.
        if self.seed_policy is None and "seed_policy" in self.model_fields_set:
            raise_violations(
                [
                    ContractViolation(
                        "NULL_NOT_ALLOWED", ("seed_policy",), "omit an unspecified seed policy"
                    )
                ]
            )
        return self


class CommonFactorsV2(CommonFactors):
    inference: InferenceFactorV2
    replay: ReplayFactor


class ScenarioFactorV2(_FrozenModel):
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    event_sequence_identity: DerivedIdentityV2

    @model_validator(mode="after")
    def _event_projection(self) -> Self:
        raise_violations(
            _projection_violation(
                self.event_sequence_identity,
                EVENT_SEQUENCE_PROJECTION_ID,
                ("event_sequence_identity",),
            )
        )
        return self


class ExperimentConfigV2(_FrozenModel):
    schema_id: Literal["experiment_config"]
    schema_version: Literal["2.0.0"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["dev_pilot"]
    configuration: Literal["B1"]
    repetition_index: PositiveInt
    common_factors: CommonFactorsV2
    scenario: ScenarioFactorV2
    randomness: RandomnessFactor
    configuration_specific: ConfigurationSpecific
    config_hash: DerivedIdentityV2
    shared_factors_fingerprint: DerivedIdentityV2

    @model_validator(mode="after")
    def _identity_and_seed_boundaries(self) -> Self:
        violations = _projection_violation(
            self.config_hash, EXPERIMENT_CONFIG_PROJECTION_ID, ("config_hash",)
        ) + _projection_violation(
            self.shared_factors_fingerprint,
            SHARED_FACTORS_PROJECTION_ID,
            ("shared_factors_fingerprint",),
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


class RunRecordV2(_FrozenModel):
    schema_id: Literal["run_record"]
    schema_version: Literal["2.0.0"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1"]
    config_hash: DerivedIdentityV2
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

    @model_validator(mode="after")
    def _outcome_and_identities(self) -> Self:
        violations = _projection_violation(
            self.config_hash, EXPERIMENT_CONFIG_PROJECTION_ID, ("config_hash",)
        ) + _projection_violation(
            self.shared_factors_fingerprint,
            SHARED_FACTORS_PROJECTION_ID,
            ("shared_factors_fingerprint",),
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
    check_envelope(artifact, schema_id, SUPPORTED_V2_RECORD_SCHEMA_VERSIONS)
    try:
        return model.model_validate(artifact)
    except ValidationError as exc:
        raise ExperimentRecordError(schema_id, tuple(violations_from_pydantic(exc))) from exc


def parse_experiment_config_v2(artifact: object) -> ExperimentConfigV2:
    return _parse(ExperimentConfigV2, EXPERIMENT_CONFIG_SCHEMA_ID, artifact)


def parse_run_record_v2(artifact: object) -> RunRecordV2:
    return _parse(RunRecordV2, RUN_RECORD_SCHEMA_ID, artifact)


def load_experiment_config_v2_json(raw: str | bytes) -> ExperimentConfigV2:
    return parse_experiment_config_v2(strict_json_loads(raw))


def load_run_record_v2_json(raw: str | bytes) -> RunRecordV2:
    return parse_run_record_v2(strict_json_loads(raw))


def dump_experiment_config_v2(config: ExperimentConfigV2) -> dict[str, JsonValue]:
    validated = parse_experiment_config_v2(
        detached_model(config, EXPERIMENT_CONFIG_SCHEMA_ID, ExperimentConfigV2)
    )
    return validated.model_dump(mode="json", exclude_unset=True)


def dump_run_record_v2(record: RunRecordV2) -> dict[str, JsonValue]:
    validated = parse_run_record_v2(detached_model(record, RUN_RECORD_SCHEMA_ID, RunRecordV2))
    return validated.model_dump(mode="json", exclude_unset=True)
