"""Bind retained independent reviews to current DEV sources without inventing attempts."""

from hashlib import sha256

import pytest
import test_draft_gold_metrics as v2

from incident_platform.evaluation.development_review import (
    REQUIRED_CHECKS,
    DevelopmentReviewSource,
    ReviewInputError,
    load_development_review_json,
    serialize_automated_dev_scores,
)
from incident_platform.evaluation.gold import gold_case_path

REVIEW_ROOT = v2.REPO / "evaluation/dev_reviews/dev-gold-r2"
# These selections are installed by this test, never supplied by a run or model.
RETAINED = {
    "dev-gold-r2-review-a": (
        "review-a.json", "dc7eaf4eaa1574c34e818937beca5758262cdb9bbd0c1a81bff7be360323bfe1",
        "agent-audit-b1-completion", "root.audit-b1-completion.dev-gold-r2-20261025",
    ),
    "dev-gold-r2-review-b": (
        "review-b.json", "bb8b4ef454c21a615d00ab5b6db7f82809a684262f21d3e1bb50349a7d9df15c",
        "agent-audit-b2-completion", "root.audit-b2-completion.dev-gold-r2-20261025",
    ),
}


class RetainedSource:
    def read_review(self, review_id: str) -> bytes | None:
        selected = RETAINED.get(review_id)
        return None if selected is None else (REVIEW_ROOT / selected[0]).read_bytes()


def test_original_review_bytes_identities_and_provisional_scope() -> None:
    assert len(v2.CATALOG) == 2 and len(v2.PACKAGE.cases) == 12
    authors = {case.author_id for case in v2.PACKAGE.cases.values()}
    assert authors == {"lehoangluan1"}
    assert {case.review_status for case in v2.PACKAGE.cases.values()} == {"draft"}
    reviewers, executions = set(), set()
    source: DevelopmentReviewSource = RetainedSource()
    for review_id, (_, digest, reviewer, execution) in RETAINED.items():
        raw = source.read_review(review_id)
        assert raw is not None and sha256(raw).hexdigest() == digest
        review = load_development_review_json(raw)
        assert review.review_id == review_id
        assert review.reviewer_id == reviewer and review.execution_ref == execution
        assert reviewer not in authors | reviewers and execution not in executions
        reviewers.add(reviewer)
        executions.add(execution)
        assert review.review_basis == "automated_dev" and review.reviewer_kind == "automated"
        assert review.split == "development" and review.rubric_version == "dev-gold-content-r1"
        assert len(review.cases) == 12
        assert all(case.verdict == "accepted" and set(case.checks) == REQUIRED_CHECKS
                   for case in review.cases)
    assert source.read_review("unselected-review") is None


@pytest.mark.parametrize("changed_source", [None, "gold", "scenario"])
def test_installed_reviews_pass_quorum_but_cannot_report_without_attempts(
    changed_source: str | None,
) -> None:
    gold = {
        key: (v2.GOLD_ROOT / gold_case_path(case)).read_bytes()
        for key, case in v2.PACKAGE.cases.items()
    }
    scenarios = {
        (seed.base.scenario_id, seed.base.scenario_version):
        (v2.REPO / "scenarios" / seed.path).read_bytes()
        for seed in v2.CATALOG
    }
    if changed_source is not None:
        selected = gold if changed_source == "gold" else scenarios
        key = next(iter(selected))
        selected[key] += b"\n"  # Equivalent parsed data is not the reviewed original bytes.
    expected = "REVIEW_NO_ATTEMPTS" if changed_source is None else "REVIEW_SOURCE_DIGEST"
    with pytest.raises(ReviewInputError) as failure:
        serialize_automated_dev_scores(
            (), catalog=v2.CATALOG, gold_sources=gold, scenario_sources=scenarios,
            review_ids=tuple(RETAINED), review_source=RetainedSource(),
            rubric_version="dev-gold-content-r1",
            content_author_ids=frozenset({"lehoangluan1"}),
        )
    assert failure.value.code == expected
