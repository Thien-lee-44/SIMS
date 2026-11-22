"""Load one scenario run for execution (SCEN-02A).

The whole seed catalog is validated and the requested instance is generated before
anything is returned, so an invalid scenario file stops a run before its first
event. The result is the run context plus a fully built, ordered event stream; the
variant oracle is not part of it (docs/architecture/scenario-contract.md §9).

`load_scenario_run` validates the catalog for one run. A batch validates it once with
`load_seed_catalog` and selects each run from that result with `select_scenario_run`,
instead of validating every unchanged file again for every run.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.model import EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant


class ScenarioRequestError(ArtifactRejectedError):
    """The requested scenario, version or condition does not exist in the catalog."""

    def __init__(self, code: str, detail: dict[str, object]) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "detail": self.detail}


@dataclass(frozen=True)
class ScenarioRunContext:
    """Scenario identity of a run; names match RunRecord (B1–B4 contract §5.3).

    Run metadata for records and traces only. It names the evidence condition, so it
    must never become reasoning input (§4): agents receive evidence, not this.
    """

    scenario_id: str
    scenario_version: str
    scenario_instance_id: str
    evidence_variant: EvidenceVariant
    source_path: str  # catalog-relative path of the scenario_base

    def to_dict(self) -> dict[str, str]:
        """JSON-ready form; the dataclass itself is not JSON-serializable."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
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
    root: Path, scenario_id: str, scenario_version: str, evidence_variant: str
) -> LoadedScenario:
    """Validate the catalog under root, then select one run from it."""
    _check_variant(evidence_variant)  # a bad request fails before the catalog is read
    return select_scenario_run(
        load_seed_catalog(root), scenario_id, scenario_version, evidence_variant
    )


def select_scenario_run(
    catalog: ValidatedCatalog,
    scenario_id: str,
    scenario_version: str,
    evidence_variant: str,
) -> LoadedScenario:
    """Resolve an exact scenario version and condition; there is no "latest" default.

    Taking a `ValidatedCatalog` from the loader or its release selector keeps the
    guarantee that the whole catalog was validated before any run selected from it,
    without re-reading any file.
    """
    if not isinstance(catalog, ValidatedCatalog):
        # Annotations are not enforced at runtime; a hand-built collection of seeds
        # must not pass as a validated catalog.
        raise TypeError("select_scenario_run needs the catalog returned by load_seed_catalog")
    wrong = [
        name
        for name, value in (("scenario_id", scenario_id), ("scenario_version", scenario_version))
        if not isinstance(value, str)
    ]
    if wrong:
        # A programming error for a direct caller (an unhashable ID would otherwise
        # escape the lookup as a bare TypeError); run_scenario records a structured
        # INVALID_RUN_REQUEST before it gets here.
        raise TypeError(f"{' and '.join(wrong)} must be a string")
    variant = _check_variant(evidence_variant)
    seed = catalog.find(scenario_id, scenario_version)
    if seed is None:
        raise ScenarioRequestError(
            "SCENARIO_NOT_FOUND",
            {
                "scenario_id": scenario_id,
                "scenario_version": scenario_version,
                "available_versions": catalog.versions(scenario_id),
            },
        )
    instance = generate_variant(seed.base, variant).instance
    context = ScenarioRunContext(
        scenario_id=instance.scenario_id,
        scenario_version=instance.scenario_version,
        scenario_instance_id=instance.scenario_instance_id,
        evidence_variant=instance.evidence_variant,
        source_path=seed.path,
    )
    return LoadedScenario(context, instance.events)
