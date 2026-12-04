"""Load reviewed answers and the SOP sources used by each case."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from incident_platform.common.content_hash import hash_bytes
from incident_platform.evaluation.case_answer_files import (
    SourceCheckedCaseAnswer,
    load_source_checked_answers,
)
from incident_platform.evaluation.case_review import (
    ReviewedAnswerSource,
    ReviewInputError,
    _verified_reviews,
)
from incident_platform.evaluation.metrics import ANSWER_SCENARIO_DIGEST, REVIEW_SOURCE_DIGEST
from incident_platform.evaluation.read_expected_answers import InstanceKey
from incident_platform.evaluation.review_case_answers import (
    CASE_ANSWER_REVIEW_RULE,
    _case_review_sources,
)
from incident_platform.experiments.sources.case_catalog import comparison_cases_for_sources
from incident_platform.scenario.case_sets import EXTENDED_CASE_SET, select_case_set
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.variants import instance_id
from incident_platform.sop.source_profile import (
    RESEARCH_COMPARISON,
    check_installed_case_source_bytes,
    install_case_sources,
)

ANSWER_AUTHOR_ID = "case-answer-author"
# Reviews apply to the exact answer and scenario bytes.
SAVED_CASE_REVIEWS: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class SavedCaseReviewSource:
    """Load the two checked reviews used to approve the current answers."""

    repository_root: Path

    def read_review(self, review_id: str) -> bytes | None:
        for selected, filename, digest in SAVED_CASE_REVIEWS:
            if review_id == selected:
                raw = (self.repository_root / "evaluation/reviews/source_checked_answers" / filename).read_bytes()
                if hash_bytes(raw) != digest:
                    raise ReviewInputError(REVIEW_SOURCE_DIGEST, "The saved review file has changed.")
                return raw
        return None


@dataclass(frozen=True)
class ReviewedExpectedResult:
    original: SourceCheckedCaseAnswer
    answer_sha256: str
    scenario_sha256: str
    sop_sha256: str
    sop_id: str
    step_set: str
    selected_step_ids: tuple[str, ...]
    source_profile_sha256: str


@dataclass(frozen=True)
class ReviewedExpectedResults:
    cases: Mapping[InstanceKey, ReviewedExpectedResult]
    review_references: tuple[tuple[str, str], ...]
    rubric_id: str
    full_reviewed_case_count: int
    review_scope: str = "Automated review of decision types for the test cases."


def load_reviewed_expected_results(
    root: Path, *, review_source: ReviewedAnswerSource,
    review_ids: tuple[str, ...], content_author_ids: frozenset[str],
) -> ReviewedExpectedResults:
    """Verify both reviews of all 48 answers before selecting the run cases."""
    profile = install_case_sources(root)
    if profile.document.purpose != RESEARCH_COMPARISON:
        raise ReviewInputError("SOURCE_CHECK_NOT_SCORED", "Source checks do not use case answers.")
    catalog = select_case_set(
        load_seed_catalog(root / "scenarios"), name=EXTENDED_CASE_SET,
    )
    answers_directory = root / "evaluation/expected_answers"
    package = load_source_checked_answers(answers_directory, catalog)
    answer_bytes = package.case_bytes
    scenario_bytes = {(seed.base.scenario_id, seed.base.scenario_input_id):
                      (root / "scenarios" / seed.file_path).read_bytes() for seed in catalog}
    cases = _case_review_sources(catalog, answer_bytes, scenario_bytes)
    references = _verified_reviews(
        review_ids=review_ids, source=review_source, rubric_id=CASE_ANSWER_REVIEW_RULE,
        content_author_ids=content_author_ids, cases=cases, answer_sources=answer_bytes,
        scenario_sources=scenario_bytes,
    )
    check_installed_case_source_bytes(profile)
    selected = comparison_cases_for_sources(profile)
    source_bindings = {(binding.scenario_id, binding.scenario_input_id): binding
                       for binding in profile.document.cases}
    answers = {}
    for selected_case in selected:
        key = selected_case.case_id, selected_case.scenario_input_id
        source_key = selected_case.scenario_id, selected_case.scenario_input_id
        reviewed_key = (
            instance_id(selected_case.scenario_id, selected_case.evidence_variant),
            selected_case.scenario_input_id,
        )
        expected_answer = cases[reviewed_key]
        binding = source_bindings[source_key]
        # The profile must identify the same source bytes the reviewers approved.
        if binding.scenario_file.sha256 != hash_bytes(scenario_bytes[source_key]):
            raise ReviewInputError(ANSWER_SCENARIO_DIGEST, "The selected scenario differs from the reviewed source.")
        answers[key] = ReviewedExpectedResult(
            original=expected_answer, answer_sha256=hash_bytes(answer_bytes[reviewed_key]),
            scenario_sha256=hash_bytes(scenario_bytes[source_key]),
            sop_sha256=binding.sop_file.sha256, sop_id=binding.sop.sop_id,
            step_set=binding.sop.step_set, selected_step_ids=binding.step_ids,
            source_profile_sha256=profile.original_profile_sha256,
        )
    return ReviewedExpectedResults(
        cases=MappingProxyType(answers), review_references=references,
        rubric_id=CASE_ANSWER_REVIEW_RULE, full_reviewed_case_count=len(cases),
    )
