"""Exact common-verifier attempt outcomes; terminal State2 remains a distinct receipt."""

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import JsonValue, field_validator, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6, SharedHashV6
from incident_platform.experiments.records import (
    ArtifactPath,
    ArtifactRefs,
    ExecutionStatus,
    FailureClass,
    RunUsage,
    SeedSupport,
)
from incident_platform.inference.model import NonNegativeInt, PositiveInt
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import FullRecord
from incident_platform.output.policy import _json_arrays
from incident_platform.scenario.model import EvidenceVariant


class RunRecordV6(FullRecord):
    """Common output3 attempt outcome, independent of a particular orchestration adapter."""

    schema_id: Literal["run_record"]
    schema_version: Literal["6.0.0"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B1", "B2", "B3"]
    adapter_id: StableId
    adapter_version: StableId
    config_hash: ConfigHashV6
    shared_factors_fingerprint: SharedHashV6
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
    final_basis: CommonBasis | None
    acceptance_basis: CommonBasis | None
    terminal_actions: tuple[ArtifactPath, ...]
    state_commit_status: Literal["not_applicable", "not_started", "confirmed_durable", "confirmed_in_process", "unresolved"]

    @field_validator("failure_details", mode="before")
    @classmethod
    def _failure_arrays(cls, value: object) -> object:
        return _json_arrays(value)

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == "completed"
        if completed == (self.failure_class is not None) or (
            (self.failure_class is None) != (self.failure_details is None)
        ):
            raise ValueError("failure metadata differs from actual execution status")
        if self.failure_class is not None and {
            "timeout": "timeout", "cancelled": "cancelled",
        }.get(self.failure_class, "failed") != self.execution_status:
            raise ValueError("failure class differs from actual execution status")
        if completed == (self.terminal_outcome is None):
            raise ValueError("only completed attempts have an observed terminal outcome")
        if self.retry_of_run_id == self.run_id:
            raise ValueError("an attempt cannot retry itself")
        if self.seed is not None and self.seed_support != "supported":
            raise ValueError("unsupported effective seed cannot be fabricated")
        raw = self.configuration == "B1"
        if raw != (self.state_commit_status == "not_applicable"):
            raise ValueError("exactly raw-B1 has no State commitment")
        if self.final_basis is not None:
            basis = self.final_basis
            if isinstance(basis, BoundRawBasis):
                scope = basis.scope.selection
                identity = scope.run_id, scope.incident_id
            else:
                identity = basis.state.run_id, basis.state.incident_id
            if isinstance(basis, BoundRawBasis) != raw or identity != (self.run_id, self.incident_id):
                raise ValueError("final basis differs from actual representation or attempt")
        if completed and (self.final_basis is None or self.state_commit_status in ("not_started", "unresolved")):
            raise ValueError("completed attempts require a confirmed final input basis")
        if completed and self.configuration in {"B2", "B3"} and self.state_commit_status != "confirmed_durable":
            raise ValueError("common State producer requires genuine durable State ownership")
        if self.state_commit_status == "unresolved" and self.final_basis is not None:
            raise ValueError("uncertain State cannot be published as a confirmed final basis")
        if self.acceptance_basis is not None and self.final_basis is not None and self.final_basis != self.acceptance_basis:
            raise ValueError("original acceptance must retain final active/raw input basis")
        if self.configuration == "B1" and self.terminal_actions:
            raise ValueError("raw B1 cannot acquire a terminal State command")
        if len(set(self.terminal_actions)) != len(self.terminal_actions):
            raise ValueError("terminal action inventory cannot repeat")
        return self


def parse_run_record_v6(value: object) -> RunRecordV6:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected an artifact object")
    check_envelope(document, "run_record", frozenset({"6.0.0"}))
    return RunRecordV6.model_validate(document)


def load_run_record_v6_json(raw: str | bytes) -> RunRecordV6:
    return parse_run_record_v6(strict_json_loads(raw))
