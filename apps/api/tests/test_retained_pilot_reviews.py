"""Actual retained DEV8 reviews: quorum evidence, not fabricated model attempts."""

import csv
from hashlib import sha256
from io import StringIO

import pytest
import test_pilot_gold_and_scoring as v3

from incident_platform.evaluation.pilot_scoring import (
    score_attempt_v3,
    serialize_pilot_scores_v3_csv,
)
from incident_platform.evaluation.pilot_review import (
    DEV8_REVIEW_RUBRIC,
    serialize_automated_dev_scores_v3,
)
from incident_platform.evaluation.development_review import (
    REQUIRED_CHECKS,
    DevelopmentReviewSource,
    ReviewInputError,
    load_development_review_json,
)
from incident_platform.evaluation.metrics import ScoringInputError

REVIEW_ROOT = v3.REPO / "evaluation/dev_reviews/dev-gold-r3"
# Application-installed selection of actual executions; a run/model cannot install it.
RETAINED = {
    "dev8-gold-r3-review-a": (
        "review-a.json",
        "19b1c71b1d6092ab849c1bbe8e21a0da3cf2858396349d7747cdbbeb2bf4c665",
        "dev8-content-reviewer-a",
        "dev8-content-review-a-20261025",
    ),
    "dev8-gold-r3-review-b": (
        "review-b.json",
        "df178f3a130390247439137214df056387e66a512d577cfac045473302664e3c",
        "dev8-content-reviewer-b",
        "dev8-content-review-b-20261025",
    ),
}


class RetainedSource:
    def read_review(self, review_id: str) -> bytes | None:
        selected = RETAINED.get(review_id)
        return None if selected is None else (REVIEW_ROOT / selected[0]).read_bytes()


def test_original_receipts_have_independent_full_source_bound_acceptances() -> None:
    assert len(v3.CATALOG) == 8 and len(v3.PACKAGE.cases) == 48
    authors = {case.author_id for case in v3.PACKAGE.cases.values()}
    assert authors == {"automated-dev8-gold-author"}
    assert {case.annotation_status for case in v3.PACKAGE.cases.values()} == {"draft"}
    source: DevelopmentReviewSource = RetainedSource()
    reviewers, executions = set(), set()
    accepted = 0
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
        assert review.rubric_version == DEV8_REVIEW_RUBRIC and review.split == "development"
        assert {(c.scenario_instance_id, c.scenario_version) for c in review.cases} == set(
            v3.PACKAGE.cases
        )
        for case in review.cases:
            key = (case.scenario_instance_id, case.scenario_version)
            gold = v3.PACKAGE.cases[key]
            assert case.verdict == "accepted" and set(case.checks) == REQUIRED_CHECKS
            assert case.rationale.strip()
            assert case.gold_sha256 == sha256(v3.GOLD_BYTES[key]).hexdigest()
            assert (
                case.scenario_sha256
                == sha256(v3.SCENARIO_BYTES[(gold.scenario_id, gold.scenario_version)]).hexdigest()
            )
            accepted += 1
    assert accepted == 96 and len(reviewers) == len(executions) == 2
    assert source.read_review("uninstalled-review") is None


@pytest.mark.parametrize("changed_source", [None, "gold", "scenario"])
def test_actual_quorum_cannot_invent_attempts_or_accept_changed_bytes(
    changed_source: str | None,
) -> None:
    gold, scenarios = dict(v3.GOLD_BYTES), dict(v3.SCENARIO_BYTES)
    if changed_source is not None:
        selected = gold if changed_source == "gold" else scenarios
        key = next(iter(selected))
        selected[key] += b"\n"  # Parsed equality does not excuse different original bytes.
    expected = {
        None: "REVIEW_NO_ATTEMPTS",
        "gold": "REVIEW_SOURCE_DIGEST",
        "scenario": "GOLD_SCENARIO_DIGEST",
    }[changed_source]
    with pytest.raises(ReviewInputError) as failure:
        serialize_automated_dev_scores_v3(
            (),
            catalog=v3.CATALOG,
            gold_sources=gold,
            scenario_sources=scenarios,
            review_ids=tuple(RETAINED),
            review_source=RetainedSource(),
            content_author_ids=frozenset({"automated-dev8-gold-author"}),
        )
    assert failure.value.code == expected


@pytest.mark.parametrize(
    ("selection", "code"),
    [
        (("dev8-gold-r3-review-a",), "REVIEW_INDEPENDENCE"),
        (("dev8-gold-r3-review-a", "dev8-gold-r3-review-a"), "REVIEW_INDEPENDENCE"),
        (("dev8-gold-r3-review-a", "uninstalled-review"), "REVIEW_UNAVAILABLE"),
    ],
)
def test_receipt_hash_or_one_verdict_is_not_quorum(selection: tuple[str, ...], code: str) -> None:
    with pytest.raises(ReviewInputError) as failure:
        serialize_automated_dev_scores_v3(
            (),
            catalog=v3.CATALOG,
            gold_sources=v3.GOLD_BYTES,
            scenario_sources=v3.SCENARIO_BYTES,
            review_ids=selection,
            review_source=RetainedSource(),
            content_author_ids=frozenset({"automated-dev8-gold-author"}),
        )
    assert failure.value.code == code


def test_synthetic_failed_attempt_export_keeps_real_receipts_and_draft_snapshot() -> None:
    # Test-only failure input. This is not retained or claimed as an actual DEV8 run/report.
    attempt = v3.attempt(run_id="synthetic-export-check", failure_class="timeout", raw_output=None)
    output = serialize_automated_dev_scores_v3(
        [attempt],
        catalog=v3.CATALOG,
        gold_sources=v3.GOLD_BYTES,
        scenario_sources=v3.SCENARIO_BYTES,
        review_ids=tuple(RETAINED),
        review_source=RetainedSource(),
        content_author_ids=frozenset({"automated-dev8-gold-author"}),
    )
    rows = list(csv.DictReader(StringIO(output)))
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "timeout" and row["scorable"] == "false"
    assert row["decision_correctness"] == "" and row["annotation_status"] == "draft"
    assert row["review_basis"] == "automated_dev"
    assert row["report_scope"] == "provisional_dev_not_expert_or_eval"
    assert row["task_profile"] == "pilot-decision-class-r1"
    assert row["review_references"] == ";".join(
        f"{key}:{selected[1]}" for key, selected in sorted(RETAINED.items())
    )
    internal = score_attempt_v3(v3.case(), attempt, catalog=v3.CATALOG)
    with pytest.raises(ScoringInputError, match="DRAFT_GOLD_NOT_REPORTABLE"):
        serialize_pilot_scores_v3_csv([internal], include_draft_annotations=False)
