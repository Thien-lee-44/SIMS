"""DEV30 operator matrix and joins over existing native batch contracts.

These application values and diagnostic views are not a new experiment schema,
execution permission, gold oracle or replacement for either native owner.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import rfc8785
from pydantic import JsonValue, TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.b4_native_records import (
    B4NativeConfigV7,
    parse_b4_native_config_json,
)
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
    exact,
)
from incident_platform.experiments.benchmark_config_identity import verify_identities_v6
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.dev30_catalog import Dev30Case, load_dev30_catalog
from incident_platform.sop.development_profile import install_development_source_profile

DtCondition = Literal["on", "off"]
Baseline = Literal["B1", "B2", "B3", "B4"]
CONDITIONS: tuple[DtCondition, ...] = ("on", "off")
BASELINES: tuple[Baseline, ...] = ("B1", "B2", "B3", "B4")
CellKey = tuple[str, int, str]
NativeConfig = ExperimentConfigV6 | B4NativeConfigV7


@dataclass(frozen=True)
class CampaignCell:
    model_key: str
    condition: DtCondition
    case: Dev30Case
    repetition_index: int
    configuration: Baseline

    @property
    def key(self) -> CellKey:
        return self.case.case_id, self.repetition_index, self.configuration


@dataclass(frozen=True)
class Dev30CampaignMatrix:
    model_key: str
    cases: tuple[Dev30Case, ...]
    repetitions: tuple[int, ...]
    replay_origin: datetime

    @property
    def cells(self) -> tuple[CampaignCell, ...]:
        return tuple(
            CampaignCell(self.model_key, condition, case, repetition, baseline)
            for condition in CONDITIONS for case in self.cases
            for repetition in self.repetitions for baseline in BASELINES
        )


def campaign_matrix(
    root: Path, *, model_key: str, repetitions: tuple[int, ...],
) -> Dev30CampaignMatrix:
    """Select all 30 DEV cases; explicit repetition labels never encode DT condition."""
    TypeAdapter(StableId).validate_python(model_key)
    if (not repetitions or any(type(index) is not int or index < 1 for index in repetitions)
            or len(set(repetitions)) != len(repetitions)):
        raise ValueError("distinct positive repetition indices are required")
    cases = load_dev30_catalog(root)
    profile = install_development_source_profile(root)
    return Dev30CampaignMatrix(
        model_key, cases, repetitions, datetime.fromisoformat(profile.document.replay_origin),
    )


@dataclass(frozen=True)
class NativeConditionBatch:
    condition: DtCondition
    common: FrozenBenchmarkPlan
    b4: tuple[B4NativeConfigV7, ...]

    def configurations(self) -> dict[CellKey, NativeConfig]:
        indexed: dict[CellKey, NativeConfig] = {}
        for config in (*self.common.configs, *self.b4):
            reference = config.reference_b3 if isinstance(config, B4NativeConfigV7) else config
            key = (reference.scenario.scenario_instance_id, reference.repetition_index,
                   config.configuration)
            if key in indexed:
                raise ValueError("campaign cell cannot repeat within a DT condition")
            indexed[key] = config
        return indexed


def read_native_batches(directory: Path) -> tuple[NativeConditionBatch, ...]:
    """Read independently frozen native files; no new campaign manifest is invented."""
    batches = []
    for condition in CONDITIONS:
        selected = directory / ("dt-" + condition)
        common = FrozenBenchmarkPlan.model_validate(
            strict_json_loads((selected / "common-plan.json").read_bytes())
        )
        b4 = tuple(parse_b4_native_config_json(path.read_bytes())
                   for path in sorted((selected / "b4").glob("*.json")))
        batches.append(NativeConditionBatch(condition, common, b4))
    return tuple(batches)


def _source_projection(document: dict[str, JsonValue]) -> None:
    """Remove only the intentional DT selector difference, not SOP/tools/permissions."""
    source = document["source_profile"]
    if not isinstance(source, dict):
        raise TypeError("native source profile must be an object")
    source.pop("digital_twin")


def _dt_comparison_projection(config: ExperimentConfigV6) -> bytes:
    common = config.common_factors.model_dump(mode="json")
    common.pop("digital_twin")
    _source_projection(common["resources"])
    specific = config.configuration_specific.model_dump(mode="json")
    _source_projection(specific["profile"] if isinstance(
        config.configuration_specific, FixedRoleConfigurationV6) else specific["resources"])
    return rfc8785.dumps({
        "common": common, "specific": specific,
        "scenario": config.scenario.model_dump(mode="json"),
        "randomness": config.randomness.model_dump(mode="json"),
    })


def validate_native_batches(
    matrix: Dev30CampaignMatrix, batches: tuple[NativeConditionBatch, ...],
) -> Mapping[DtCondition, NativeConditionBatch]:
    """Enforce full coverage and fixed-agent DT pairing, without granting runtime admission."""
    if len(batches) != 2 or {batch.condition for batch in batches} != set(CONDITIONS):
        raise ValueError("exactly one separate native batch per DT condition is required")
    by_condition = {batch.condition: batch for batch in batches}
    identities = {(batch.common.configs[0].suite_id, batch.common.configs[0].batch_id)
                  for batch in batches}
    if len(identities) != 2:
        raise ValueError("DT conditions require distinct immutable batch identities")
    expected = {cell.key for cell in matrix.cells if cell.condition == "on"}
    cases = {case.case_id: case for case in matrix.cases}
    models: set[bytes] = set()
    for batch in batches:
        FrozenBenchmarkPlan.model_validate(batch.common)
        indexed = batch.configurations()
        if len({config.config_id for config in indexed.values()}) != len(indexed):
            raise ValueError("native configuration IDs must identify distinct campaign cells")
        if set(indexed) != expected:
            raise ValueError("native batches must cover every DEV30 case/repetition and all B1-B4")
        b3 = {config.config_id: config for config in batch.common.configs
              if config.configuration == "B3"}
        for config in batch.common.configs:
            case = cases[config.scenario.scenario_instance_id]
            verify_identities_v6(config, case.scenario, replay_origin=matrix.replay_origin)
            models.add(exact(config.common_factors.model))
            source = config.common_factors.resources.source_profile
            if batch.condition == "on":
                if not source.digital_twin or config.common_factors.digital_twin.status != "resolved":
                    raise ValueError("DT-on requires actual frozen DT selectors and source identity")
            elif source.digital_twin or config.common_factors.digital_twin.status != "not_applicable":
                raise ValueError("DT-off requires no DT observations and an explicit absent DT factor")
        for config in batch.b4:
            B4NativeConfigV7.model_validate(config)
            original = b3.get(config.reference_b3.config_id)
            if original is None or exact(original) != exact(config.reference_b3):
                raise ValueError("B4 must reference the original B3 config in its own DT batch")
            if config.workflow_profile.sources.dt_owner != ("installed" if batch.condition == "on" else "absent"):
                raise ValueError("B4 DT owner differs from its declared condition")
    if len(models) != 1:
        raise ValueError("models must be separate operator campaigns")
    on, off = (by_condition[condition].configurations() for condition in CONDITIONS)
    for key in expected:
        left, right = on[key], off[key]
        if isinstance(left, ExperimentConfigV6) and isinstance(right, ExperimentConfigV6):
            if _dt_comparison_projection(left) != _dt_comparison_projection(right):
                raise ValueError("DT comparison changed an agent/scenario/model/settings/SOP/scoring factor")
        elif isinstance(left, B4NativeConfigV7) and isinstance(right, B4NativeConfigV7):
            a = left.workflow_profile.model_dump(mode="json")
            b = right.workflow_profile.model_dump(mode="json")
            _source_projection(a["adaptive"]["episode"])
            _source_projection(b["adaptive"]["episode"])
            a["sources"].pop("dt_owner")
            b["sources"].pop("dt_owner")
            if rfc8785.dumps(a) != rfc8785.dumps(b):
                raise ValueError("B4 DT comparison changed its fixed orchestration or role resources")
        else:
            raise ValueError("DT comparison changed baseline representation")
    return by_condition
