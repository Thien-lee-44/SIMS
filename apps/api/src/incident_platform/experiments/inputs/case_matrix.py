"""Match planned cases and repeat counts across the B1–B4 comparison."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import TypeAdapter

from incident_platform.contracts.baselines import BASELINES, Baseline
from incident_platform.contracts.fields import StableId
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_CONDITIONS,
    DigitalTwinCondition,
)
from incident_platform.experiments.sources.case_catalog import (
    ComparisonCase,
    load_comparison_cases,
)
from incident_platform.sop.source_profile import install_case_sources

CellKey = tuple[str, int, str]


@dataclass(frozen=True)
class CampaignCell:
    model_key: str
    condition: DigitalTwinCondition
    case: ComparisonCase
    repetition_index: int
    configuration: Baseline

    @property
    def key(self) -> CellKey:
        return self.case.case_id, self.repetition_index, self.configuration


@dataclass(frozen=True)
class CampaignMatrix:
    model_key: str
    cases: tuple[ComparisonCase, ...]
    repetitions: tuple[int, ...]
    replay_origin: datetime

    @property
    def cells(self) -> tuple[CampaignCell, ...]:
        return tuple(
            CampaignCell(self.model_key, condition, case, repetition, baseline)
            for condition in DIGITAL_TWIN_CONDITIONS for case in self.cases
            for repetition in self.repetitions for baseline in BASELINES
        )


def campaign_matrix(
    root: Path, *, model_key: str, repetitions: tuple[int, ...],
) -> CampaignMatrix:
    TypeAdapter(StableId).validate_python(model_key)
    if (not repetitions or any(type(index) is not int or index < 1 for index in repetitions)
            or len(set(repetitions)) != len(repetitions)):
        raise ValueError("distinct positive repetition indices are required")
    cases = load_comparison_cases(root)
    profile = install_case_sources(root)
    return CampaignMatrix(
        model_key, cases, repetitions, datetime.fromisoformat(profile.document.replay_origin),
    )
