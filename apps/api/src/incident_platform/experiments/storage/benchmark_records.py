"""Read saved attempts and the state linked to each outcome."""

from collections.abc import Mapping
from typing import Final, Literal, Self, get_args

from pydantic import JsonValue, field_validator, model_validator

from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.experiment_hashes import (
    BenchmarkConfigHash,
    BenchmarkSharedSettingsHash,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_CANCELLED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    SEED_SUPPORTED,
    STATE_NOT_SAVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
    ArtifactPath,
    ArtifactRefs,
    ExecutionStatus,
    FailureClass,
    RunUsage,
    SeedSupport,
    SourceRunMethod,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.output.reference_output import CommonBasis, RawEvidenceScopeBasis
from incident_platform.scenario.model import EvidenceVariant

ModelTestRunKind = Literal["model_test_run"]
MODEL_TEST_RUN: Final = get_args(ModelTestRunKind)[0]


class ModelBenchmarkRunRecord(FullRecord):
    """Save the outcome, source checks and measurements for a model test run."""

    schema_id: ModelTestRunKind
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3"]
    run_method: SourceRunMethod
    config_hash: BenchmarkConfigHash
    comparison_inputs_hash: BenchmarkSharedSettingsHash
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
    final_basis: CommonBasis | None
    acceptance_basis: CommonBasis | None
    finish_attempts: tuple[ArtifactPath, ...]
    state_commit_status: Literal["not_applicable", "not_started", "confirmed_durable", "confirmed_in_process", "unresolved"]

    @field_validator("failure_details", mode="before")
    @classmethod
    def _failure_arrays(cls, value: object) -> object:
        return _json_arrays(value)

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == RUN_COMPLETED
        if completed == (self.failure_class is not None) or (
            (self.failure_class is None) != (self.failure_details is None)
        ):
            raise ValueError("failure metadata differs from actual execution status")
        if self.failure_class is not None and {
            RUN_FAILURE_TIMEOUT: RUN_TIMED_OUT, RUN_FAILURE_CANCELLED: RUN_CANCELLED,
        }.get(self.failure_class, RUN_FAILED) != self.execution_status:
            raise ValueError("failure class differs from actual execution status")
        if completed == (self.final_outcome is None):
            raise ValueError("only completed attempts have an observed final outcome")
        if self.retry_of_run_id == self.run_id:
            raise ValueError("an attempt cannot retry itself")
        if self.seed is not None and self.seed_support != SEED_SUPPORTED:
            raise ValueError("unsupported effective seed cannot be fabricated")
        raw = self.configuration == B1
        if raw != (self.state_commit_status == NO_STATE_TO_SAVE):
            raise ValueError("Only B1 uses the status for a run that does not save incident state.")
        if self.final_basis is not None:
            basis = self.final_basis
            if isinstance(basis, RawEvidenceScopeBasis):
                scope = basis.scope.selection
                identity = scope.run_id, scope.incident_id
            else:
                identity = basis.state.run_id, basis.state.incident_id
            if isinstance(basis, RawEvidenceScopeBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("final basis differs from actual representation or attempt")
        if completed and (self.final_basis is None or self.state_commit_status in (STATE_NOT_SAVED, STATE_SAVE_UNCONFIRMED)):
            raise ValueError("completed attempts require a confirmed final input basis")
        if completed and self.configuration in {B2, B3} and self.state_commit_status != STATE_SAVED:
            raise ValueError("Producing a state result requires the original persistent state store.")
        if self.state_commit_status == STATE_SAVE_UNCONFIRMED and self.final_basis is not None:
            raise ValueError("uncertain State cannot be published as a confirmed final basis")
        if self.acceptance_basis is not None and self.final_basis is not None and self.final_basis != self.acceptance_basis:
            raise ValueError("The saved output check needs the incident state or raw evidence used for the reply.")
        if self.configuration == B1 and self.finish_attempts:
            raise ValueError("B1 cannot use a final decision command that needs incident state.")
        if len(set(self.finish_attempts)) != len(self.finish_attempts):
            raise ValueError("final action inventory cannot repeat")
        return self


def parse_model_benchmark_record(value: object) -> ModelBenchmarkRunRecord:
    document = copy_source_values(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    return ModelBenchmarkRunRecord.model_validate(document)


def load_model_benchmark_record_json(raw: str | bytes) -> ModelBenchmarkRunRecord:
    return parse_model_benchmark_record(strict_json_loads(raw))
