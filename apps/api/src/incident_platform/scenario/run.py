"""Load and order a case's evidence before the first event can run.

A batch can share a checked catalog across its runs. The result gives the
run context and evidence stream. Tests get the expected changes separately.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.model import EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant


class ScenarioRequestError(ArtifactRejectedError):
    """The requested scenario, input set or condition does not exist in the catalog."""

    def __init__(self, code: str, detail: dict[str, object]) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class ScenarioRunContext:
    """Scenario identity of a run; names match RunRecord.

    Run metadata for records and traces only. It names the evidence condition, so it
    must never become reasoning input: agents receive evidence, not this.
    """

    scenario_id: str
    scenario_input_id: str
    scenario_instance_id: str
    evidence_variant: EvidenceVariant
    source_path: str  # catalog-relative path of the scenario_base

    def to_dict(self) -> dict[str, str]:
        """JSON-ready form; the dataclass itself is not JSON-serializable."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_input_id": self.scenario_input_id,
            "scenario_instance_id": self.scenario_instance_id,
            "evidence_variant": self.evidence_variant,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class LoadedScenario:
    context: ScenarioRunContext
    events: tuple[EvidenceInjectionEvent, ...]  # delivery order; sequence 1..n


def _is_evidence_variant(value: str) -> TypeGuard[EvidenceVariant]:
    return value in EVIDENCE_VARIANTS


def _check_variant(evidence_variant: str) -> EvidenceVariant:
    if not _is_evidence_variant(evidence_variant):
        raise ScenarioRequestError(
            "UNKNOWN_EVIDENCE_VARIANT",
            {"evidence_variant": evidence_variant, "supported": list(EVIDENCE_VARIANTS)},
        )
    return evidence_variant


def load_scenario_run(
    root: Path, scenario_id: str, scenario_input_id: str, evidence_variant: str
) -> LoadedScenario:
    """Validate the catalog under root, then select one run from it."""
    _check_variant(evidence_variant)  # a bad request fails before the catalog is read
    return select_scenario_run(
        load_seed_catalog(root), scenario_id, scenario_input_id, evidence_variant
    )


def select_scenario_run(
    catalog: ValidatedCatalog,
    scenario_id: str,
    scenario_input_id: str,
    evidence_variant: str,
) -> LoadedScenario:
    """Choose a named input set and evidence condition from the checked catalog."""
    if not isinstance(catalog, ValidatedCatalog):
        # Annotations are not enforced at runtime; a hand-built collection of seeds
        # must not pass as a validated catalog.
        raise TypeError("select_scenario_run needs the catalog returned by load_seed_catalog")
    wrong = [
        name
        for name, value in (("scenario_id", scenario_id), ("scenario_input_id", scenario_input_id))
        if not isinstance(value, str)
    ]
    if wrong:
        # A programming error for a direct caller (an unhashable ID would otherwise
        # escape the lookup as a bare TypeError); run_scenario records a structured
        # INVALID_RUN_REQUEST before it gets here.
        raise TypeError(f"{' and '.join(wrong)} must be a string")
    variant = _check_variant(evidence_variant)
    seed = catalog.find(scenario_id, scenario_input_id)
    if seed is None:
        raise ScenarioRequestError(
            "SCENARIO_NOT_FOUND",
            {
                "scenario_id": scenario_id,
                "scenario_input_id": scenario_input_id,
                "available_input_ids": catalog.input_ids(scenario_id),
            },
        )
    instance = generate_variant(seed.base, variant).instance
    context = ScenarioRunContext(
        scenario_id=instance.scenario_id,
        scenario_input_id=instance.scenario_input_id,
        scenario_instance_id=instance.scenario_instance_id,
        evidence_variant=instance.evidence_variant,
        source_path=seed.path,
    )
    return LoadedScenario(context, instance.events)
