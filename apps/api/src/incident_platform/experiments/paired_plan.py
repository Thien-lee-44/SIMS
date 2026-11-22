"""Nested development execution plan and exact export_manifest@2.0.0.

Checkpoint records use the existing manifest family. The plan is a nested declaration,
not an independent schema, and grants no execution or checkpoint authority.
"""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments._validation import detached_model
from incident_platform.experiments.b1 import B1Prompt
from incident_platform.experiments.batch import _planned_release_selections
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_identities import configuration_id_v3, configure_input_v3
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    ExperimentConfigV3,
    SpecificV3,
)
from incident_platform.experiments.pilot_batch import PilotBatchPlanV2, plan_configs_v2
from incident_platform.experiments.records import (
    ArtifactEntry,
    ArtifactPath,
    MissingRun,
    RunUsage,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant
from incident_platform.tracing.model import TraceLimits


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


def configuration_flag(specific: SpecificV3) -> Literal["B1", "B2"]:
    return "B2" if isinstance(specific, B2ConfigurationSpecific) else "B1"


class FrozenExecutionPlan(_Frozen):
    pilot_plan: PilotBatchPlanV2
    inputs: Annotated[tuple[SpecificV3, ...], Field(min_length=1, max_length=2)]
    prompts: Annotated[tuple[B1Prompt, ...], Field(min_length=1)]
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _unique_inputs(self) -> Self:
        _planned_release_selections(self.pilot_plan)
        flags = [configuration_flag(value) for value in self.inputs]
        refs = [prompt.prompt for prompt in self.prompts]
        if len(set(flags)) != len(flags) or len(set(refs)) != len(refs):
            raise ValueError("execution inputs and prompt references must be unique")
        if set(refs) != {value.prompt for value in self.inputs}:
            raise ValueError("the frozen prompts must exactly cover the selected inputs")
        return self

    def prompt_for(self, config: ExperimentConfigV3) -> B1Prompt:
        return next(p for p in self.prompts if p.prompt == config.configuration_specific.prompt)

    def expected_ids(self) -> tuple[str, ...]:
        return tuple(
            configuration_id_v3(cell, repetition, configuration_flag(specific))
            for cell in self.pilot_plan.instances
            for repetition in range(1, self.pilot_plan.repetitions + 1)
            for specific in self.inputs
        )


def snapshot_plan(plan: FrozenExecutionPlan) -> FrozenExecutionPlan:
    return FrozenExecutionPlan.model_validate(
        detached_model(plan, "export_manifest", FrozenExecutionPlan)
    )


def derive_execution_configs(
    plan: FrozenExecutionPlan, catalog: ValidatedCatalog
) -> tuple[tuple[ExperimentConfigV3, ScenarioDefinition], ...]:
    checked = snapshot_plan(plan)
    result: list[tuple[ExperimentConfigV3, ScenarioDefinition]] = []
    for old in plan_configs_v2(checked.pilot_plan, catalog):
        seed = catalog.find(old.scenario.scenario_id, old.scenario.scenario_version)
        if seed is None:
            raise ExportIntegrityError("planned source is unavailable")
        source = generate_variant(seed.base, old.scenario.evidence_variant).instance
        for specific in checked.inputs:
            result.append((configure_input_v3(old, source, specific), source))
    return tuple(result)


class ReservedAttempt(_Frozen):
    run_id: StableId
    trace_id: StableId
    config_id: StableId
    retry_of_run_id: StableId | None
    usage: RunUsage


class ExportManifestV2(_Frozen):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["2.0.0"]
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    created_at: UtcTimestamp
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    plan: FrozenExecutionPlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: ReservedAttempt | None

    @model_validator(mode="after")
    def _entries(self) -> Self:
        for values in (
            self.config_refs,
            self.runs,
            self.result_refs,
            tuple(item.path for item in self.artifact_index),
            tuple(item.config_id for item in self.missing_or_unexecuted),
        ):
            if len(set(values)) != len(values):
                raise ValueError("manifest entries must be unique")
        if (self.checkpoint_sequence == 0) != (self.parent_manifest_sha256 is None):
            raise ValueError("only the root checkpoint has no parent")
        return self


def load_manifest_v2(raw: str | bytes) -> ExportManifestV2:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise ExportIntegrityError("manifest must be an object")
    check_envelope(document, "export_manifest", frozenset({"2.0.0"}))
    return ExportManifestV2.model_validate(document)
