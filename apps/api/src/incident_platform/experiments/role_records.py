"""Exact multi-call B3 observations; inspection is not source or execution authority."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, JsonValue, StrictBool, StrictStr, model_validator

from incident_platform.agents.roles import ROLE_SET, RoleId
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.acceptance_record import OutputAcceptanceRecord
from incident_platform.experiments.fixed_role_config import (
    ExperimentConfigV4,
    RoleConfigurationSpecific,
)
from incident_platform.experiments.fixed_role_hashes import ConfigHashV4, SharedHashV4
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import (
    ArtifactEntry,
    ArtifactPath,
    CostMeasurement,
    ExecutionStatus,
    FailureClass,
    MissingRun,
    RunUsage,
    Sha256Hex,
)
from incident_platform.inference.model import (
    InferenceRequest,
    InferenceResult,
    Measurement,
    NonNegativeInt,
    PositiveInt,
    ToolRequest,
)
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.scenario.model import EvidenceVariant
from incident_platform.state.binding import StateBinding
from incident_platform.state.delta import StateDelta
from incident_platform.state.model import IncidentState


class RoleRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _detach(cls, value: object) -> object:
        if isinstance(value, BaseModel):
            return detached_model(value, "role_execution", cls)
        return value


class SourceRead(RoleRecord):
    operation: Literal["sop", "evidence", "current_evaluation", "history_requirement", "history_missing", "history_evaluation", "context", "snapshot"]
    selector: StrictStr
    # Exact bytes of JSON source reads are retained by lossless UTF-8 text encoding.
    documents: tuple[StrictStr, ...] | None



class ToolObservation(RoleRecord):
    action_id: StableId
    status: Literal["succeeded", "rejected", "error", "timeout"]
    result: dict[str, JsonValue] | None
    error_code: StrictStr | None
    handler_invoked: StrictBool


class StageObservation(RoleRecord):
    role_id: RoleId
    status: Literal["succeeded", "rejected", "error", "timeout", "cancelled", "not_started"]
    error_code: StrictStr | None
    requests: tuple[InferenceRequest, ...]
    inference_results: tuple[InferenceResult, ...]
    tool_executions: tuple[ToolObservation, ...]
    tool_requests: tuple[ToolRequest, ...]
    accepted_delta_ids: tuple[StableId, ...]


class RoleExecutionRecord(RoleRecord):
    schema_id: Literal["role_execution"]
    schema_version: Literal["1.0.0"]
    run_id: StableId
    incident_id: StableId
    scenario_run: dict[str, JsonValue]
    initial_state: IncidentState
    ingestion_deltas: tuple[StateDelta, ...]
    role_initial_state: IncidentState
    role_deltas: tuple[StateDelta, ...]
    final_snapshot: IncidentState
    canonical_evidence: tuple[AnyEvidenceRecord, ...]
    stages: tuple[StageObservation, ...]
    calls: tuple[InferenceResult, ...]
    output_contexts: tuple[FullOutputContext, ...]
    acceptance: OutputAcceptanceRecord | None
    source_reads: tuple[SourceRead, ...]

    @property
    def reasoning_input(self) -> InferenceRequest | None:
        return next((request for stage in self.stages for request in stage.requests), None)

    @model_validator(mode="after")
    def _scope(self) -> Self:
        if self.initial_state.state_version != 0 or self.initial_state.evidence_refs:
            raise ValueError("role execution starts before ingestion at State zero")
        for state in (self.initial_state, self.role_initial_state, self.final_snapshot):
            if (state.run_id, state.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("State belongs to another role attempt")
        if self.stages and tuple(s.role_id for s in self.stages) != tuple(r.role_id for r in ROLE_SET):
            raise ValueError("retain all five roles including not-started roles")
        requests = [r for stage in self.stages for r in stage.requests]
        if len({r.call_id for r in requests}) != len(requests):
            raise ValueError("duplicate role call request")
        if len({r.call_id for r in self.calls}) != len(self.calls):
            raise ValueError("duplicate role call observation")
        observed: tuple[InferenceRequest | InferenceResult, ...] = (*requests, *self.calls)
        for call in observed:
            if (call.context.run_id, call.context.incident_id) != (self.run_id, self.incident_id):
                raise ValueError("cross-run inference observation")
        return self


class RunRecordV4(RoleRecord):
    schema_id: Literal["run_record"]
    schema_version: Literal["4.0.0"]
    run_id: StableId
    config_id: StableId
    suite_id: StableId
    batch_id: StableId
    configuration: Literal["B3"]
    config_hash: ConfigHashV4
    shared_factors_fingerprint: SharedHashV4
    scenario_id: StableId
    scenario_version: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    repetition_index: PositiveInt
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
    execution_ref: ArtifactPath
    trace_ref: ArtifactPath
    ingestion_trace_ref: ArtifactPath
    usage: RunUsage
    final_state: StateBinding
    seed_observations: Literal["per_call_in_execution_record"]

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        completed = self.execution_status == "completed"
        if completed != (self.failure_class is None) or completed != (self.terminal_outcome is not None):
            raise ValueError("only a completed attempt has a terminal outcome without failure")
        if (self.failure_class is None) != (self.failure_details is None):
            raise ValueError("failure details require a failure class")
        if self.failure_class is not None and self.execution_status != {
            "cancelled": "cancelled", "timeout": "timeout",
        }.get(self.failure_class, "failed"):
            raise ValueError("failure status mismatch")
        if (self.final_state.run_id, self.final_state.incident_id) != (self.run_id, self.incident_id):
            raise ValueError("final State belongs to another attempt")
        if self.finished_at < self.started_at:
            raise ValueError("attempt finishes before it starts")
        return self


class RoleExecutionPlan(RoleRecord):
    configs: tuple[ExperimentConfigV4, ...]
    execution_scope: Literal["simulated_engineering", "execution_unverified"]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        if not self.configs or len({c.config_id for c in self.configs}) != len(self.configs):
            raise ValueError("role plan requires unique explicit configurations")
        if len({(c.suite_id, c.batch_id) for c in self.configs}) != 1:
            raise ValueError("one role plan covers one suite/batch")
        if any(c.configuration != "B3" or not isinstance(c.configuration_specific, RoleConfigurationSpecific)
               for c in self.configs):
            raise ValueError("this execution profile runs only fixed B3")
        cells = {(c.scenario.scenario_instance_id, c.scenario.scenario_version, c.repetition_index)
                 for c in self.configs}
        if len(cells) != len(self.configs):
            raise ValueError("duplicate role matrix cell")
        return self


class ExportManifestV3(RoleRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["3.0.0"]
    export_id: StableId
    created_at: UtcTimestamp
    plan: RoleExecutionPlan
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: ReservedAttempt | None
    result_refs: tuple[ArtifactPath, ...]

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        for values in (self.config_refs, self.runs, tuple(e.path for e in self.artifact_index)):
            if len(set(values)) != len(values):
                raise ValueError("duplicate manifest inventory entry")
        if self.result_refs:
            raise ValueError("no scoring artifact is registered for this role profile")
        if (self.checkpoint_sequence == 0) != (self.parent_manifest_sha256 is None):
            raise ValueError("only the root has no checkpoint parent")
        return self


def load_role_record[T: RoleRecord](raw: str | bytes, model: type[T], family: str, version: str) -> T:
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise TypeError("role artifact must be an object")
    check_envelope(document, family, frozenset({version}))
    return model.model_validate(document)


def role_usage(record: RoleExecutionRecord) -> RunUsage:
    calls = record.calls
    request_count = sum(len(stage.requests) for stage in record.stages)
    complete = len(calls) == request_count

    def total(field: str) -> Measurement:
        values = [getattr(call.usage, field) for call in calls]
        if not complete or any(value.value is None for value in values):
            return Measurement.unavailable("one-or-more-call-measurements-unavailable")
        return Measurement.reported(sum(value.value for value in values))

    tools = [tool for stage in record.stages for tool in stage.tool_requests]
    return RunUsage(
        agent_calls=Measurement.reported(request_count),
        llm_calls=(Measurement.reported(sum(call.adapter_invoked for call in calls)) if complete
                   else Measurement.unavailable("one-or-more-call-results-unavailable")),
        tool_calls=Measurement.reported(len(tools)),
        retrieval_calls=Measurement.reported(sum(tool.name in (
            "source.material.read", "sop.read", "dt.graph.read",
        ) for tool in tools)),
        input_tokens=total("input_tokens"), output_tokens=total("output_tokens"),
        provider_latency_ms=total("provider_latency_ms"),
        provider_cost=CostMeasurement.unavailable("the inference port reports no provider cost"),
    )
