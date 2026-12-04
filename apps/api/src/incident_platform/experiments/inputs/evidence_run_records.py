"""Read evidence run settings and results. Input checks recompute claimed hashes."""

from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    model_validator,
)

from incident_platform.contracts.artifact_references import JsonFormat, Sha256Algorithm
from incident_platform.contracts.errors import (
    NULL_NOT_ALLOWED,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.check_records import copy_model_fields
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
    CommonFactors,
    ConfigurationSpecific,
    EvidenceBatchKind,
    ExecutionStatus,
    FailureClass,
    InferenceFactor,
    MissingHash,
    RandomnessFactor,
    RunUsage,
    SeedSupport,
    Sha256Hex,
    parse_saved_run_data,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.scenario.model import EvidenceVariant

EVIDENCE_RUN_SETTINGS_KIND: Final = "evidence_run_settings"
EVIDENCE_RUN_RECORD_KIND: Final = "evidence_run_record"

EVENT_SEQUENCE_HASH_RULE: Final = "case-event-order"
EVIDENCE_SHARED_SETTINGS_HASH_RULE: Final = "shared-run-settings"
EVIDENCE_RUN_SETTINGS_HASH_RULE: Final = "run-settings"
RunHashInput = Literal["case-event-order", "shared-run-settings", "run-settings"]


class _RunData(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ComputedIdentity(_RunData):
    """A parsed claim; metadata is registered but the digest still needs verification."""

    status: Literal["computed"]
    value: Sha256Hex
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: RunHashInput


SavedHashIdentity = Annotated[ComputedIdentity | MissingHash, Field(discriminator="status")]


def check_saved_hash_rule(
    identity: SavedHashIdentity, expected: str, loc: tuple[str | int, ...]
) -> list[ContractViolation]:
    if isinstance(identity, ComputedIdentity) and identity.hash_fields != expected:
        return [
            ContractViolation("HASH_FIELDS_MISMATCH", (*loc, "hash_fields"), expected)
        ]
    return []


class ReplayFactor(_RunData):
    origin_policy: Literal["fixed-utc-start"]
    replay_origin: UtcTimestamp


class RunInferenceFactor(InferenceFactor):
    # Optional duplicate storage is accepted only when it agrees with randomness.
    seed_policy: StableId | None = None

    @model_validator(mode="after")
    def _no_null_seed_policy(self) -> Self:
        # Validation sets the default to None. Check which fields were sent
        # so an explicit null still fails after another validation pass.
        if self.seed_policy is None and "seed_policy" in self.model_fields_set:
            raise_violations(
                [
                    ContractViolation(
                        NULL_NOT_ALLOWED, ("seed_policy",), "Leave out the seed policy if the run does not have one."
                    )
                ]
            )
        return self


class EvidenceRunFactors(CommonFactors):
    inference: RunInferenceFactor
    replay: ReplayFactor


class EvidenceCaseSettings(_RunData):
    scenario_id: StableId
    scenario_input_id: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    event_sequence_identity: SavedHashIdentity

    @model_validator(mode="after")
    def _check_event_hash(self) -> Self:
        raise_violations(
            check_saved_hash_rule(
                self.event_sequence_identity,
                EVENT_SEQUENCE_HASH_RULE,
                ("event_sequence_identity",),
            )
        )
        return self


class EvidenceRunSettings(_RunData):
    schema_id: Literal["evidence_run_settings"]
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: EvidenceBatchKind
    configuration: Literal["B1"]
    repetition_index: PositiveInt
    common_factors: EvidenceRunFactors
    scenario: EvidenceCaseSettings
    randomness: RandomnessFactor
    configuration_specific: ConfigurationSpecific
    config_hash: SavedHashIdentity
    comparison_inputs_hash: SavedHashIdentity

    @model_validator(mode="after")
    def _check_hash_rules_and_seed(self) -> Self:
        violations = check_saved_hash_rule(
            self.config_hash, EVIDENCE_RUN_SETTINGS_HASH_RULE, ("config_hash",)
        ) + check_saved_hash_rule(
            self.comparison_inputs_hash,
            EVIDENCE_SHARED_SETTINGS_HASH_RULE,
            ("comparison_inputs_hash",),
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


class EvidenceRunRecord(_RunData):
    schema_id: Literal["evidence_run_record"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1"]
    config_hash: SavedHashIdentity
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

    @model_validator(mode="after")
    def _outcome_and_identities(self) -> Self:
        violations = check_saved_hash_rule(
            self.config_hash, EVIDENCE_RUN_SETTINGS_HASH_RULE, ("config_hash",)
        ) + check_saved_hash_rule(
            self.comparison_inputs_hash,
            EVIDENCE_SHARED_SETTINGS_HASH_RULE,
            ("comparison_inputs_hash",),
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


def parse_evidence_run_settings(artifact: object) -> EvidenceRunSettings:
    return parse_saved_run_data(EvidenceRunSettings, EVIDENCE_RUN_SETTINGS_KIND, artifact)


def parse_evidence_run_record(artifact: object) -> EvidenceRunRecord:
    return parse_saved_run_data(EvidenceRunRecord, EVIDENCE_RUN_RECORD_KIND, artifact)


def load_evidence_run_settings_json(raw: str | bytes) -> EvidenceRunSettings:
    return parse_evidence_run_settings(strict_json_loads(raw))


def load_evidence_run_record_json(raw: str | bytes) -> EvidenceRunRecord:
    return parse_evidence_run_record(strict_json_loads(raw))


def dump_evidence_run_settings(config: EvidenceRunSettings) -> dict[str, JsonValue]:
    validated = parse_evidence_run_settings(
        copy_model_fields(config, EVIDENCE_RUN_SETTINGS_KIND, EvidenceRunSettings)
    )
    return validated.model_dump(mode="json", exclude_unset=True)


def dump_evidence_run_record(record: EvidenceRunRecord) -> dict[str, JsonValue]:
    validated = parse_evidence_run_record(copy_model_fields(record, EVIDENCE_RUN_RECORD_KIND, EvidenceRunRecord))
    return validated.model_dump(mode="json", exclude_unset=True)
