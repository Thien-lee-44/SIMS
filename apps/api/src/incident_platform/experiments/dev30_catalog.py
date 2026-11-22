"""Opt-in 30-case DEV8 selection for an internal, all-DT paired experiment."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import EvidenceVariant, IncidentFamily, ScenarioDefinition
from incident_platform.scenario.variants import generate_variant
from incident_platform.sop.development_profile import (
    PROFILE_PATH,
    InstalledDevelopmentProfile,
    install_development_source_profile,
)

DEV30_SOURCE_PROFILE_SHA256 = "0acea409a13cc0c0e624539a097197b7eb88a5626df2db02bcf04f66fd0573e8"

# Selected prospectively by family and condition, not by model output or labels.
# Indices retain the explicit, reviewed DEV30 order without opening another catalog.
_FIRE = (
    "fire-corridor-smoke-01",
    "fire-multiarea-smoke-01",
    "fire-panel-smoke-01",
    "fire-smoke-room-01",
)
_EQUIPMENT = (
    "equipment-ahu-fan-fault-01",
    "equipment-cooling-degradation-01",
    "equipment-coupled-power-cooling-01",
    "equipment-ups-power-01",
)
_BLOCKS: tuple[tuple[EvidenceVariant, tuple[int, ...], tuple[int, ...]], ...] = (
    ("clean", (0, 1, 2), (0, 1)),
    ("delayed", (1, 2), (1, 2, 3)),
    ("duplicate", (2, 3, 0), (0, 1)),
    ("stale_irrelevant", (0, 1), (1, 2, 3)),
    ("missing", (1, 2, 3), (3, 0)),
    ("conflicting", (3, 0), (2, 3, 0)),
)


# DEV10 is an opt-in pilot scheduled from the frozen DEV30 catalog, not a new
# evidence catalog. Cover its eight base scenarios, equally across families,
# with two deliberate repetitions of the same base under missing/conflicting
# evidence. No model result or gold label participates in selection.
DEV10_CASE_IDS = frozenset({
    "fire-corridor-smoke-01.clean",
    "fire-panel-smoke-01.clean",
    "equipment-ahu-fan-fault-01.clean",
    "equipment-cooling-degradation-01.clean",
    "fire-multiarea-smoke-01.missing",
    "fire-smoke-room-01.missing",
    "equipment-ups-power-01.missing",
    "fire-smoke-room-01.conflicting",
    "equipment-coupled-power-cooling-01.conflicting",
    "equipment-ups-power-01.conflicting",
})


@dataclass(frozen=True)
class Dev30Case:
    """Internal scheduling value, not an oracle or runtime reasoning payload."""

    family: IncidentFamily
    scenario: ScenarioDefinition = field(repr=False)

    @property
    def case_id(self) -> str:
        return self.scenario.scenario_instance_id

    @property
    def scenario_id(self) -> str:
        return self.scenario.scenario_id

    @property
    def scenario_version(self) -> str:
        return self.scenario.scenario_version

    @property
    def evidence_variant(self) -> EvidenceVariant:
        return self.scenario.evidence_variant


def _install_dev30_profile(repository_root: Path) -> InstalledDevelopmentProfile:
    profile_file = repository_root / PROFILE_PATH
    if sha256(profile_file.read_bytes()).hexdigest() != DEV30_SOURCE_PROFILE_SHA256:
        raise RawSourceError("DEV30_PROFILE_MISMATCH", "DEV30 requires the pinned profile bytes")
    installed = install_development_source_profile(repository_root)
    if installed.original_profile_sha256 != DEV30_SOURCE_PROFILE_SHA256:
        raise RawSourceError("DEV30_PROFILE_MISMATCH", "profile changed during installation")
    return installed


def load_dev30_catalog(repository_root: Path) -> tuple[Dev30Case, ...]:
    """Verify original sources and generate the matrix through the accepted DEV8 reader."""
    return _catalog_from_installed_profile(_install_dev30_profile(repository_root))


def _catalog_from_installed_profile(installed: InstalledDevelopmentProfile) -> tuple[Dev30Case, ...]:
    bases = {
        binding.scenario_id: load_scenario_base_json(raw)
        for binding, raw in zip(installed.document.cases, installed.scenario_bytes, strict=True)
    }
    if set(bases) != set(_FIRE + _EQUIPMENT):
        raise RawSourceError("DEV30_BASES_MISMATCH", "DEV30 requires all eight selected DEV8 bases")

    selected = []
    for variant, fire_indices, equipment_indices in _BLOCKS:
        case_ids = (*(_FIRE[i] for i in fire_indices), *(_EQUIPMENT[i] for i in equipment_indices))
        for case_id in case_ids:
            family: IncidentFamily = "fire_smoke" if case_id in _FIRE else "equipment_utility"
            base = bases[case_id]
            if base.incident_families != (family,):
                raise RawSourceError("DEV30_FAMILY_MISMATCH", "scenario has a different family")
            # Use only the instance. The variant generator's oracle must not enter execution.
            scenario = generate_variant(base, variant).instance
            selected.append(Dev30Case(family=family, scenario=scenario))

    family_counts = Counter(case.family for case in selected)
    variant_counts = Counter(case.evidence_variant for case in selected)
    base_counts = Counter(case.scenario_id for case in selected)
    if (
        len(selected) != 30
        or len({case.case_id for case in selected}) != 30
        or family_counts != {"fire_smoke": 15, "equipment_utility": 15}
        or variant_counts != {variant: 5 for variant, _, _ in _BLOCKS}
        or set(base_counts) != set(bases)
        or sorted(base_counts.values()) != [3, 3, 4, 4, 4, 4, 4, 4]
    ):
        raise RawSourceError("DEV30_MATRIX_MISMATCH", "DEV30 coverage or uniqueness differs")
    return tuple(selected)
