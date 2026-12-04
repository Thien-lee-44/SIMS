"""Check matching runs and record attempts that are waiting to finish."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import Field, model_validator

from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.benchmark_settings import (
    ModelBenchmarkRunSettings,
    SingleAgentBenchmarkSettings,
)
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.finish_case import RunFinishRecord
from incident_platform.experiments.runs.verified_tool_run import BenchmarkExecutionRecord
from incident_platform.experiments.storage.benchmark_state_history import ActiveBenchmarkHistory
from incident_platform.experiments.storage.recover_tool_runs import CommonRecoveryRecord
from incident_platform.experiments.storage.run_records import (
    ArtifactEntry,
    ArtifactPath,
    MissingRun,
    RunUsage,
    SavedRunStructure,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.tracing.model import ModelBenchmarkTrace


class BenchmarkPlan(FullRecord):
    policy_version: Literal["matched-run-plan"]
    configs: Annotated[tuple[ModelBenchmarkRunSettings, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        if len({config.config_id for config in self.configs}) != len(self.configs):
            raise ValueError("planned configurations must be distinct")
        if len({(config.suite_id, config.batch_id) for config in self.configs}) != 1:
            raise ValueError("one immutable plan requires one suite and batch")
        cells: set[tuple[str, str, str, int, str]] = set()
        pairs: dict[tuple[str, str, str, int], list[ModelBenchmarkRunSettings]] = {}
        for config in self.configs:
            key = (config.scenario.scenario_id, config.scenario.scenario_input_id,
                   config.scenario.evidence_variant, config.repetition_index)
            cell = (*key, config.configuration)
            if cell in cells:
                raise ValueError("original matrix cell cannot repeat")
            cells.add(cell)
            pairs.setdefault(key, []).append(config)
        for values in pairs.values():
            first = values[0]
            for value in values[1:]:
                if (write_model_json(value.common_factors) != write_model_json(first.common_factors)
                    or write_model_json(value.scenario) != write_model_json(first.scenario)
                    or write_model_json(value.randomness) != write_model_json(first.randomness)):
                    raise ValueError("matched cells must share all actual common values and sources")
            singles = [value.configuration_specific.resources for value in values
                       if isinstance(value.configuration_specific, SingleAgentBenchmarkSettings)]
            if any(write_model_json(value) != write_model_json(singles[0]) for value in singles[1:]):
                raise ValueError("B1/B2 must share actual single-agent instructions and resources")
        return self


class UnfinishedBenchmarkAttempt(FullRecord):
    reservation: ReservedAttempt
    execution: BenchmarkExecutionRecord | None
    action_trace: ModelBenchmarkTrace | None
    ingestion_trace: ModelBenchmarkTrace | None
    recovery: CommonRecoveryRecord | None
    inputs: dict[str, str]
    finish_attempts: tuple[RunFinishRecord, ...]
    active_history: ActiveBenchmarkHistory | None = None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        expected = self.reservation.run_id, self.reservation.trace_id
        if self.execution is not None and (self.execution.run_id, self.execution.trace_id) != expected:
            raise ValueError("The execution does not match the reserved attempt.")
        if self.action_trace is not None and (self.action_trace.run_id, self.action_trace.trace_id) != expected:
            raise ValueError("The trace does not match the reserved attempt.")
        if self.ingestion_trace is not None and (self.ingestion_trace.run_id != expected[0]
            or self.ingestion_trace.trace_id == expected[1]):
            raise ValueError("The ingestion trace must be separate and use the same run ID.")
        if self.recovery is not None and self.recovery.run_id != expected[0]:
            raise ValueError("The recovery record belongs to another run.")
        if self.execution is not None and any(
            (action.run_id, action.trace_id, action.incident_id) != (
                self.execution.run_id, self.execution.trace_id, self.execution.incident_id)
            for action in self.finish_attempts
        ):
            raise ValueError("The final step belongs to another attempt.")
        if self.active_history is not None:
            from incident_platform.state.saved_state import load_saved_state_json
            saved_state = load_saved_state_json(self.active_history.saved_state_bytes)
            if self.recovery is None or saved_state.saved_state_id != self.recovery.initial_saved_state_id:
                raise ValueError("The saved history must start at the state named for recovery.")
            if (self.active_history.target.run_id, self.active_history.target.incident_id) != (self.recovery.run_id, self.recovery.incident_id):
                raise ValueError("The saved state history belongs to another incident.")
            if (self.execution is not None and self.execution.acceptance is not None
                and (self.execution.acceptance.context.basis.kind != "state"
                     or self.execution.acceptance.context.basis.state != self.active_history.target)):
                raise ValueError("original acceptance cannot rebase its saved active history")
        return self


ModelTestManifestKind = Literal["model_test_manifest"]
MODEL_TEST_MANIFEST: Final = get_args(ModelTestManifestKind)[0]


class BenchmarkManifest(FullRecord):
    schema_id: ModelTestManifestKind
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    created_at: UtcTimestamp
    plan: BenchmarkPlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: UnfinishedBenchmarkAttempt | None
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    total_attempt_usage: RunUsage
    inspection: SavedRunStructure

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        first = self.plan.configs[0]
        if (self.suite_id, self.batch_id) != (first.suite_id, first.batch_id):
            raise ValueError("manifest differs from complete saved plan")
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
            raise ValueError("The unfinished attempt is outside the run plan.")
        return self


def load_benchmark_manifest(raw: str | bytes) -> BenchmarkManifest:
    value = strict_json_loads(raw)
    if not isinstance(value, Mapping):
        raise TypeError("The model test manifest must be an object.")
    return BenchmarkManifest.model_validate(value)
