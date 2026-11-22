"""Exact neutral-verifier plan and owned pending-attempt checkpoint progression."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    SingleAgentConfigurationV6,
    exact,
)
from incident_platform.experiments.benchmark_state_history import ActiveBenchmarkHistory
from incident_platform.experiments.common_recovery import CommonRecoveryRecord
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import (
    ArtifactEntry,
    ArtifactPath,
    MissingRun,
    RunUsage,
    Sha256Hex,
)
from incident_platform.experiments.terminal_action import TerminalActionRecord
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.tracing.model import TraceRecordV6


class FrozenBenchmarkPlan(FullRecord):
    policy_version: Literal["neutral-owned-matrix-r1"]
    configs: Annotated[tuple[ExperimentConfigV6, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        if len({config.config_id for config in self.configs}) != len(self.configs):
            raise ValueError("planned configurations must be distinct")
        if len({(config.suite_id, config.batch_id) for config in self.configs}) != 1:
            raise ValueError("one immutable plan requires one suite and batch")
        cells: set[tuple[str, str, str, int, str]] = set()
        pairs: dict[tuple[str, str, str, int], list[ExperimentConfigV6]] = {}
        for config in self.configs:
            key = (config.scenario.scenario_id, config.scenario.scenario_version,
                   config.scenario.evidence_variant, config.repetition_index)
            cell = (*key, config.configuration)
            if cell in cells:
                raise ValueError("original matrix cell cannot repeat")
            cells.add(cell)
            pairs.setdefault(key, []).append(config)
        for values in pairs.values():
            first = values[0]
            for value in values[1:]:
                if (exact(value.common_factors) != exact(first.common_factors)
                    or exact(value.scenario) != exact(first.scenario)
                    or exact(value.randomness) != exact(first.randomness)):
                    raise ValueError("matched cells must share all actual common values and sources")
            singles = [value.configuration_specific.resources for value in values
                       if isinstance(value.configuration_specific, SingleAgentConfigurationV6)]
            if any(exact(value) != exact(singles[0]) for value in singles[1:]):
                raise ValueError("B1/B2 must share actual single-agent instructions and resources")
        return self


class PendingBenchmarkAttempt(FullRecord):
    reservation: ReservedAttempt
    execution: CommonExecutionRecordV2 | None
    action_trace: TraceRecordV6 | None
    ingestion_trace: TraceRecordV6 | None
    recovery: CommonRecoveryRecord | None
    inputs: dict[str, str]
    terminal_actions: tuple[TerminalActionRecord, ...]
    active_history: ActiveBenchmarkHistory | None = None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        expected = self.reservation.run_id, self.reservation.trace_id
        if self.execution is not None and (self.execution.run_id, self.execution.trace_id) != expected:
            raise ValueError("pending execution differs from original reserved attempt")
        if self.action_trace is not None and (self.action_trace.run_id, self.action_trace.trace_id) != expected:
            raise ValueError("pending trace differs from original reserved attempt")
        if self.ingestion_trace is not None and (self.ingestion_trace.run_id != expected[0]
            or self.ingestion_trace.trace_id == expected[1]):
            raise ValueError("actual ingestion must retain its distinct same-run trace")
        if self.recovery is not None and self.recovery.run_id != expected[0]:
            raise ValueError("pending recovery belongs to another run")
        if self.execution is not None and any(
            (action.run_id, action.trace_id, action.incident_id) != (
                self.execution.run_id, self.execution.trace_id, self.execution.incident_id)
            for action in self.terminal_actions
        ):
            raise ValueError("terminal work belongs to another pending attempt")
        if self.active_history is not None:
            from incident_platform.state.snapshot import load_state_snapshot_json
            snapshot = load_state_snapshot_json(self.active_history.snapshot_json)
            if self.recovery is None or snapshot.snapshot_id != self.recovery.initial_snapshot_id:
                raise ValueError("active history requires its original recovery snapshot")
            if (self.active_history.target.run_id, self.active_history.target.incident_id) != (self.recovery.run_id, self.recovery.incident_id):
                raise ValueError("active history belongs to another pending incident")
            if (self.execution is not None and self.execution.acceptance is not None
                and (self.execution.acceptance.context.basis.kind != "state"
                     or self.execution.acceptance.context.basis.state != self.active_history.target)):
                raise ValueError("original acceptance cannot rebase its retained active history")
        return self


class BenchmarkManifest(FullRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["5.0.0"]
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    created_at: UtcTimestamp
    plan: FrozenBenchmarkPlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: PendingBenchmarkAttempt | None
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    total_attempt_usage: RunUsage
    inspection: Literal["structural-original-observations-only"]

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        first = self.plan.configs[0]
        if (self.suite_id, self.batch_id) != (first.suite_id, first.batch_id):
            raise ValueError("manifest differs from complete frozen plan")
        if self.planned_run_count != len(self.plan.configs) or len(self.config_refs) != self.planned_run_count:
            raise ValueError("every original planned cell needs its exact configuration")
        if (self.checkpoint_sequence == 0) != (self.parent_manifest_sha256 is None):
            raise ValueError("checkpoint sequence and parent differ")
        for values in (self.config_refs, self.runs, self.result_refs,
                       tuple(entry.path for entry in self.artifact_index),
                       tuple(item.config_id for item in self.missing_or_unexecuted)):
            if len(set(values)) != len(values):
                raise ValueError("artifact/missing inventory cannot repeat")
        selected = {config.config_id for config in self.plan.configs}
        if any(item.config_id not in selected for item in self.missing_or_unexecuted):
            raise ValueError("missing cell is outside original plan")
        if self.in_flight is not None and self.in_flight.reservation.config_id not in selected:
            raise ValueError("pending attempt is outside original plan")
        return self


def load_benchmark_manifest(raw: str | bytes) -> BenchmarkManifest:
    value = strict_json_loads(raw)
    if not isinstance(value, Mapping):
        raise TypeError("exact manifest5 object required")
    check_envelope(value, "export_manifest", frozenset({"5.0.0"}))
    return BenchmarkManifest.model_validate(value)
