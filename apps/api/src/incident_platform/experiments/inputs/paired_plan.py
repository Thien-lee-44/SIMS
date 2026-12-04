"""Read the paired B1 and B2 plan and its saved file list."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.inputs.check_records import copy_model_fields
from incident_platform.experiments.inputs.paired_hashes import (
    build_raw_or_state_config,
    raw_or_state_config_id,
)
from incident_platform.experiments.runs.evidence_batch import _planned_scenario_inputs
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    build_evidence_run_settings,
)
from incident_platform.experiments.runs.run_from_evidence import B1Prompt
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    PairedRunSettings,
    RawAndStateRunSettings,
)
from incident_platform.experiments.storage.run_records import (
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


class _ReadOnlyPlanRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


def configuration_flag(specific: PairedRunSettings) -> Literal["B1", "B2"]:
    return B2 if isinstance(specific, B2ConfigurationSpecific) else B1


class PairedRunPlan(_ReadOnlyPlanRecord):
    case_plan: EvidenceRunPlan
    inputs: Annotated[tuple[PairedRunSettings, ...], Field(min_length=1, max_length=2)]
    prompts: Annotated[tuple[B1Prompt, ...], Field(min_length=1)]
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _unique_inputs(self) -> Self:
        _planned_scenario_inputs(self.case_plan)
        flags = [configuration_flag(value) for value in self.inputs]
        refs = [prompt.prompt for prompt in self.prompts]
        if len(set(flags)) != len(flags) or len(set(refs)) != len(refs):
            raise ValueError("execution inputs and prompt references must be unique")
        if set(refs) != {value.prompt for value in self.inputs}:
            raise ValueError("the checked prompts must exactly cover the selected inputs")
        return self

    def prompt_for(self, config: RawAndStateRunSettings) -> B1Prompt:
        return next(p for p in self.prompts if p.prompt == config.configuration_specific.prompt)

    def expected_ids(self) -> tuple[str, ...]:
        return tuple(
            raw_or_state_config_id(cell, repetition, configuration_flag(specific))
            for cell in self.case_plan.instances
            for repetition in range(1, self.case_plan.repetitions + 1)
            for specific in self.inputs
        )


def copy_run_plan(plan: PairedRunPlan) -> PairedRunPlan:
    return PairedRunPlan.model_validate(
        copy_model_fields(plan, PAIRED_RUN_MANIFEST, PairedRunPlan)
    )


def build_execution_configs(
    plan: PairedRunPlan, catalog: ValidatedCatalog
) -> tuple[tuple[RawAndStateRunSettings, ScenarioDefinition], ...]:
    checked = copy_run_plan(plan)
    result: list[tuple[RawAndStateRunSettings, ScenarioDefinition]] = []
    for old in build_evidence_run_settings(checked.case_plan, catalog):
        seed = catalog.find(old.scenario.scenario_id, old.scenario.scenario_input_id)
        if seed is None:
            raise ExportIntegrityError("planned source is unavailable")
        source = generate_variant(seed.base, old.scenario.evidence_variant).instance
        for specific in checked.inputs:
            result.append((build_raw_or_state_config(old, source, specific), source))
    return tuple(result)


class ReservedAttempt(_ReadOnlyPlanRecord):
    run_id: StableId
    trace_id: StableId
    config_id: StableId
    retry_of_run_id: StableId | None
    usage: RunUsage


PairedRunManifestKind = Literal["paired_run_manifest"]
PAIRED_RUN_MANIFEST: Final = get_args(PairedRunManifestKind)[0]


class RawAndStateManifest(_ReadOnlyPlanRecord):
    schema_id: PairedRunManifestKind
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["workflow_check"]
    created_at: UtcTimestamp
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    plan: PairedRunPlan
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


def load_paired_manifest(raw: str | bytes) -> RawAndStateManifest:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise ExportIntegrityError("manifest must be an object")
    return RawAndStateManifest.model_validate(document)
