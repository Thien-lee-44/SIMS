"""Reviewed pilot Gold3 selection plus separately bound DEV30 SOP source metadata.

Original gold and review bytes remain unchanged. Pilot review is not approval of
a new native task oracle, action catalogue or source-profile content review.
Nothing in this module is an agent input or a runtime source owner.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from incident_platform.evaluation.development_review import (
    DevelopmentReviewSource,
    ReviewInputError,
    _verified_reviews,
)
from incident_platform.evaluation.gold import InstanceKey
from incident_platform.evaluation.pilot_gold import (
    DevelopmentGoldCaseV3,
    gold_case_path_v3,
    load_development_gold_package_v3,
)
from incident_platform.evaluation.pilot_review import DEV8_REVIEW_RUBRIC, _gold_sources_v3
from incident_platform.experiments.dev30_catalog import load_dev30_catalog
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.development_release import select_development_release
from incident_platform.sop.development_profile import install_development_source_profile

# Original immutable receipts documented in development-gold-and-pilot-metrics §12.4.
RETAINED_GOLD3_REVIEWS = (
    ("dev8-gold-r3-review-a", "review-a.json",
     "19b1c71b1d6092ab849c1bbe8e21a0da3cf2858396349d7747cdbbeb2bf4c665"),
    ("dev8-gold-r3-review-b", "review-b.json",
     "df178f3a130390247439137214df056387e66a512d577cfac045473302664e3c"),
)


@dataclass(frozen=True)
class RetainedGold3ReviewSource:
    """Explicit installation of the actual historical review receipts, never new verdicts."""

    repository_root: Path

    def read_review(self, review_id: str) -> bytes | None:
        for selected, filename, digest in RETAINED_GOLD3_REVIEWS:
            if review_id == selected:
                raw = (self.repository_root / "evaluation/dev_reviews/dev-gold-r3" / filename).read_bytes()
                if sha256(raw).hexdigest() != digest:
                    raise ReviewInputError("REVIEW_SOURCE_DIGEST", "retained review bytes changed")
                return raw
        return None


@dataclass(frozen=True)
class Dev30GoldCase:
    original: DevelopmentGoldCaseV3
    gold_sha256: str
    scenario_sha256: str
    sop_sha256: str
    sop_id: str
    sop_data_version: str
    selected_step_ids: tuple[str, ...]
    source_profile_sha256: str


@dataclass(frozen=True)
class Dev30GoldSelection:
    cases: Mapping[InstanceKey, Dev30GoldCase]
    review_references: tuple[tuple[str, str], ...]
    rubric_version: str
    full_reviewed_case_count: int
    review_scope: str = "automated DEV pilot-decision-class-r1 only; not a native full-task oracle"


def load_dev30_gold(
    root: Path, *, review_source: DevelopmentReviewSource,
    review_ids: tuple[str, ...], content_author_ids: frozenset[str],
) -> Dev30GoldSelection:
    """Verify full original 48-case quorum before selecting the prospective 30 cases."""
    catalog = select_development_release(load_seed_catalog(root / "scenarios"), release_id="dev8-r1")
    gold_root = root / "evaluation/dev_gold3"
    package = load_development_gold_package_v3(gold_root, catalog)
    gold_bytes = {key: (gold_root / gold_case_path_v3(case)).read_bytes()
                  for key, case in package.cases.items()}
    scenario_bytes = {(seed.base.scenario_id, seed.base.scenario_version):
                      (root / "scenarios" / seed.path).read_bytes() for seed in catalog}
    cases = _gold_sources_v3(catalog, gold_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=review_ids, source=review_source, rubric_version=DEV8_REVIEW_RUBRIC,
        content_author_ids=content_author_ids, cases=cases, gold_sources=gold_bytes,
        scenario_sources=scenario_bytes,
    )
    selected = load_dev30_catalog(root)
    profile = install_development_source_profile(root)
    source_bindings = {(binding.scenario_id, binding.scenario_version): binding
                       for binding in profile.document.cases}
    retained = {}
    for selected_case in selected:
        key = selected_case.case_id, selected_case.scenario_version
        gold = cases[key]
        source_key = gold.scenario_id, gold.scenario_version
        binding = source_bindings[source_key]
        # The profile independently binds the same original scenario, plus the SOP.
        if binding.scenario_file.sha256 != sha256(scenario_bytes[source_key]).hexdigest():
            raise ReviewInputError("GOLD_SCENARIO_DIGEST", "DEV30 profile and reviewed scenario differ")
        retained[key] = Dev30GoldCase(
            original=gold, gold_sha256=sha256(gold_bytes[key]).hexdigest(),
            scenario_sha256=sha256(scenario_bytes[source_key]).hexdigest(),
            sop_sha256=binding.sop_file.sha256, sop_id=binding.sop.sop_id,
            sop_data_version=binding.sop.sop_data_version, selected_step_ids=binding.step_ids,
            source_profile_sha256=profile.original_profile_sha256,
        )
    return Dev30GoldSelection(
        cases=MappingProxyType(retained), review_references=references,
        rubric_version=DEV8_REVIEW_RUBRIC, full_reviewed_case_count=len(cases),
    )
