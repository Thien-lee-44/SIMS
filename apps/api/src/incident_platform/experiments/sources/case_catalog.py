"""Find the cases available for a paired comparison."""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.scenario.case_sets import comparison_case_id
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import (
    EvidenceVariant,
    IncidentFamily,
    ScenarioDefinition,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant
from incident_platform.sop.source_profile import (
    RESEARCH_COMPARISON,
    SOURCE_CHECK,
    ComparisonCaseSelection,
    InstalledCaseSources,
    SourceProfilePurpose,
    install_case_sources,
)

CASE_SET_COVERAGE_MISMATCH: Final = "CASE_SET_COVERAGE_MISMATCH"


@dataclass(frozen=True)
class ComparisonCase:
    family: IncidentFamily
    scenario: ScenarioDefinition = field(repr=False)
    in_standard_set: bool
    in_b4_check: bool

    @property
    def case_id(self) -> str:
        return self.scenario.scenario_instance_id

    @property
    def scenario_id(self) -> str:
        return self.scenario.scenario_id

    @property
    def scenario_input_id(self) -> str:
        return self.scenario.scenario_input_id

    @property
    def evidence_variant(self) -> EvidenceVariant:
        return self.scenario.evidence_variant


def load_comparison_cases(repository_root: Path) -> tuple[ComparisonCase, ...]:
    """Check the source files and build the comparison case list."""
    return comparison_cases_for_sources(install_case_sources(repository_root))


def comparison_cases_for_sources(installed: InstalledCaseSources) -> tuple[ComparisonCase, ...]:
    return _build_catalog(
        installed.selection.comparison_cases, installed.scenario_bytes, installed.document.purpose,
    )


@dataclass(frozen=True)
class _CaseKey:
    case_id: str
    scenario_id: str
    scenario_input_id: str


@lru_cache(maxsize=1)
def _read_case_keys(
    choices: tuple[ComparisonCaseSelection, ...],
    scenario_bytes: tuple[bytes, ...],
    purpose: SourceProfilePurpose,
) -> tuple[_CaseKey, ...]:
    return tuple(
        _CaseKey(case.case_id, case.scenario_id, case.scenario_input_id)
        for case in _build_catalog(choices, scenario_bytes, purpose)
    )


def find_case_key(installed: InstalledCaseSources, case_id: str) -> _CaseKey | None:
    keys = _read_case_keys(
        installed.selection.comparison_cases, installed.scenario_bytes, installed.document.purpose,
    )
    return next(
        (key for key in keys if key.case_id == case_id),
        None,
    )


def _build_catalog(
    choices: tuple[ComparisonCaseSelection, ...],
    scenario_bytes: tuple[bytes, ...],
    purpose: SourceProfilePurpose,
) -> tuple[ComparisonCase, ...]:
    sources = tuple(load_scenario_base_json(raw) for raw in scenario_bytes)
    bases = {base.scenario_id: base for base in sources}
    if len(bases) != len(sources):
        raise RawSourceError("CASE_SET_MISMATCH", "Select one source file for each scenario.")

    selected = []
    for choice in choices:
        base = bases.get(choice.scenario_id)
        if base is None:
            raise RawSourceError("CASE_SET_MISMATCH", "A selected case has no checked source file.")
        if len(base.incident_families) != 1:
            raise RawSourceError("CASE_FAMILY_MISMATCH", "A comparison case needs one incident family.")
        scenario = generate_variant(base, choice.evidence_variant).instance
        scenario = scenario.model_copy(update={
            "scenario_instance_id": comparison_case_id(scenario.scenario_id, choice.evidence_variant),
        })
        selected.append(ComparisonCase(
            family=base.incident_families[0],
            scenario=scenario,
            in_standard_set=choice.standard,
            in_b4_check=choice.b4_check,
        ))

    if len({case.case_id for case in selected}) != len(selected) or {
        case.scenario_id for case in selected
    } != set(bases):
        raise RawSourceError(CASE_SET_COVERAGE_MISMATCH, "Select each source and list each case once.")
    if purpose == RESEARCH_COMPARISON:
        _check_research_selection(selected, set(bases))
    if purpose == SOURCE_CHECK and any(case.in_standard_set or case.in_b4_check for case in selected):
        raise RawSourceError(CASE_SET_COVERAGE_MISMATCH, "Clear the research and B4 routing flags for source checks.")
    return tuple(selected)


def _check_research_selection(selected: list[ComparisonCase], scenario_ids: set[str]) -> None:
    family_counts = Counter(case.family for case in selected)
    variant_counts = Counter(case.evidence_variant for case in selected)
    base_counts = Counter(case.scenario_id for case in selected)
    if (
        len(selected) != 30
        or family_counts != {"fire_smoke": 15, "equipment_utility": 15}
        or variant_counts != {variant: 5 for variant in EVIDENCE_VARIANTS}
        or sorted(base_counts.values()) != [3, 3, 4, 4, 4, 4, 4, 4]
    ):
        raise RawSourceError(CASE_SET_COVERAGE_MISMATCH, "The case list has missing or repeated cases.")
    standard = [case for case in selected if case.in_standard_set]
    b4_check = [case for case in selected if case.in_b4_check]
    if (
        len(standard) != 10
        or {case.scenario_id for case in standard} != scenario_ids
        or Counter(case.family for case in standard) != {"fire_smoke": 5, "equipment_utility": 5}
        or len(b4_check) != 3
        or any(not case.in_standard_set for case in b4_check)
    ):
        raise RawSourceError(CASE_SET_COVERAGE_MISMATCH, "Check the standard and B4 case selections.")
