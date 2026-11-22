"""Explicit config5 matrix and manifest4; declaration is not execution/resume authority."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.experiments.identities import _canonical
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    RawSingleAgent,
    StateSingleAgent,
)
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import (
    ArtifactEntry,
    ArtifactPath,
    MissingRun,
    RunUsage,
    Sha256Hex,
)
from incident_platform.inference.model import NonNegativeInt
from incident_platform.output.full_model import FullRecord


class FrozenCommonPlan(FullRecord):
    policy_version: Literal["common-output3-matrix-r1"]
    configs: Annotated[tuple[ExperimentConfigV5, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _matrix(self) -> Self:
        if len({c.config_id for c in self.configs}) != len(self.configs):
            raise ValueError("matrix config identities must be unique")
        if len({(c.suite_id, c.batch_id) for c in self.configs}) != 1:
            raise ValueError("one frozen matrix must share a suite and batch")
        seen: set[tuple[str, str, str, int, str]] = set()
        pairs: dict[tuple[str, str, str, int], list[ExperimentConfigV5]] = {}
        for config in self.configs:
            key = (config.scenario.scenario_id, config.scenario.scenario_version,
                   config.scenario.evidence_variant, config.repetition_index)
            cell = (*key, config.configuration)
            if cell in seen:
                raise ValueError("matrix contains duplicate original attempt cells")
            seen.add(cell)
            pairs.setdefault(key, []).append(config)
        for configs in pairs.values():
            common = configs[0].common_factors
            if any(_canonical(c.common_factors.model_dump(mode="json")) != _canonical(common.model_dump(mode="json")) for c in configs[1:]):
                raise ValueError("matched cells must share complete effective common factors")
            if any((c.scenario, c.randomness) != (configs[0].scenario, configs[0].randomness) for c in configs[1:]):
                raise ValueError("matched cells must share exact selected source and randomization")
            singles = [c.configuration_specific for c in configs if isinstance(
                c.configuration_specific, RawSingleAgent | StateSingleAgent,
            )]
            if singles and any(
                (s.prompt, s.instructions) != (singles[0].prompt, singles[0].instructions)
                for s in singles[1:]
            ):
                raise ValueError("B1/B2 matched cells must share the actual prompt instructions")
        return self


class CommonExportManifest(FullRecord):
    schema_id: Literal["export_manifest"]
    schema_version: Literal["4.0.0"]
    export_id: StableId
    suite_id: StableId
    batch_id: StableId
    batch_kind: Literal["development_execution"]
    created_at: UtcTimestamp
    plan: FrozenCommonPlan
    checkpoint_sequence: NonNegativeInt
    parent_manifest_sha256: Sha256Hex | None
    in_flight: ReservedAttempt | None
    planned_run_count: NonNegativeInt
    config_refs: tuple[ArtifactPath, ...]
    runs: tuple[ArtifactPath, ...]
    artifact_index: tuple[ArtifactEntry, ...]
    result_refs: tuple[ArtifactPath, ...]
    missing_or_unexecuted: tuple[MissingRun, ...]
    total_attempt_usage: RunUsage

    @model_validator(mode="after")
    def _inventory(self) -> Self:
        first = self.plan.configs[0]
        if (self.suite_id, self.batch_id) != (first.suite_id, first.batch_id):
            raise ValueError("manifest differs from its frozen matrix")
        if self.planned_run_count != len(self.plan.configs) or len(self.config_refs) != self.planned_run_count:
            raise ValueError("all planned original attempts require explicit configs")
        for values in (
            self.config_refs, self.runs, self.result_refs,
            tuple(entry.path for entry in self.artifact_index),
            tuple(missing.config_id for missing in self.missing_or_unexecuted),
        ):
            if len(set(values)) != len(values):
                raise ValueError("manifest inventory contains duplicate entries")
        if (self.checkpoint_sequence == 0) != (self.parent_manifest_sha256 is None):
            raise ValueError("checkpoint sequence and parent reference differ")
        selected = {config.config_id for config in self.plan.configs}
        if any(missing.config_id not in selected for missing in self.missing_or_unexecuted):
            raise ValueError("missing attempt is outside the declared matrix")
        if self.in_flight is not None and self.in_flight.config_id not in selected:
            raise ValueError("reservation is outside the declared matrix")
        return self


def load_common_manifest(raw: str | bytes) -> CommonExportManifest:
    return parse_common_manifest(strict_json_loads(raw))


def parse_common_manifest(value: object) -> CommonExportManifest:
    document = source_snapshot(value)
    if not isinstance(document, Mapping):
        raise TypeError("expected manifest object")
    check_envelope(document, "export_manifest", frozenset({"4.0.0"}))
    return CommonExportManifest.model_validate(document)
