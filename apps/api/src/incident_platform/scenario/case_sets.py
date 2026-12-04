"""Choose the scenario files for a named case set."""

from types import MappingProxyType

from pydantic import TypeAdapter

from incident_platform.contracts.fields import StableId
from incident_platform.scenario.catalog import (
    ScenarioInputSelectionError,
    ValidatedCatalog,
    select_scenario_inputs,
)
from incident_platform.scenario.model import SAMPLE_CASE_GROUP, BASE_REPORTS, EvidenceVariant
from incident_platform.scenario.variants import ScenarioWithCopyRule

SMOKE_IN_ROOM = "smoke_in_room"
AIR_HANDLER_FAN_FAULT = "air_handler_fan_fault"

# All comparison plans use this order, selected before any model runs.
FIRE_SOURCE_CASES = (
    "smoke_in_corridor",
    "smoke_in_several_areas",
    "smoke_near_power_panel",
    SMOKE_IN_ROOM,
)
EQUIPMENT_SOURCE_CASES = (
    AIR_HANDLER_FAN_FAULT,
    "weak_cooling",
    "power_and_cooling_faults",
    "backup_power_fault",
)
REPORTS_WITH_COPIES = "reports_with_copies"
STANDARD_SOURCE_CASES = (
    (SMOKE_IN_ROOM, REPORTS_WITH_COPIES),
    (AIR_HANDLER_FAN_FAULT, REPORTS_WITH_COPIES),
)
_STANDARD_SCENARIO_IDS = frozenset(scenario_id for scenario_id, _ in STANDARD_SOURCE_CASES)
ADDED_CASES = tuple(
    (scenario_id, REPORTS_WITH_COPIES)
    for scenario_id in FIRE_SOURCE_CASES + EQUIPMENT_SOURCE_CASES
    if scenario_id not in _STANDARD_SCENARIO_IDS
)
STANDARD_CASE_SET = "standard-cases"
EXTENDED_CASE_SET = "extended-cases"
CASE_SETS = MappingProxyType(
    {
        STANDARD_CASE_SET: STANDARD_SOURCE_CASES,
        EXTENDED_CASE_SET: STANDARD_SOURCE_CASES + ADDED_CASES,
    }
)
_EVIDENCE_NAMES: MappingProxyType[EvidenceVariant, str] = MappingProxyType({
    BASE_REPORTS: "complete-evidence",
    "delayed": "late-evidence",
    "duplicate": "copied-evidence",
    "stale_irrelevant": "old-and-unrelated-evidence",
    "missing": "missing-evidence",
    "conflicting": "conflicting-evidence",
})
_CASE_ID: TypeAdapter[str] = TypeAdapter(StableId)


def comparison_case_id(scenario_id: str, evidence_variant: EvidenceVariant) -> str:
    return _CASE_ID.validate_python(f"{scenario_id.replace('_', '-')}-{evidence_name(evidence_variant)}")


def evidence_name(variant: EvidenceVariant) -> str:
    return _EVIDENCE_NAMES[variant]


def case_set_sources(case_set_id: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(case_set_id, str) or case_set_id not in CASE_SETS:
        raise ScenarioInputSelectionError("CASE_SET_NOT_FOUND", {})
    return CASE_SETS[case_set_id]


def select_case_set(catalog: ValidatedCatalog, *, name: str) -> ValidatedCatalog:
    """Select the exact scenario files and check their split and format."""
    selected = select_scenario_inputs(catalog, case_set_sources(name))
    for seed in selected:
        if seed.base.split != SAMPLE_CASE_GROUP or not isinstance(seed.base, ScenarioWithCopyRule):
            raise ScenarioInputSelectionError(
                "CASE_SET_SOURCE_INVALID",
                {
                    "scenario_id": seed.base.scenario_id,
                    "scenario_input_id": seed.base.scenario_input_id,
                },
            )
    return selected
