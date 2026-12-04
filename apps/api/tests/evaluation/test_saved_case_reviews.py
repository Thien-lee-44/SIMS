"""Check that two independent reviews cover exact answer and source bytes."""

import csv
from hashlib import sha256
from io import StringIO

import pytest
import test_review_and_scoring_with_sources as reviewed_answers

from incident_platform.evaluation.case_review import (
    REQUIRED_CHECKS,
    ReviewInputError,
    load_answer_review,
)
from incident_platform.evaluation.metrics import ScoringInputError
from incident_platform.evaluation.review_case_answers import (
    CASE_ANSWER_REVIEW_RULE,
    format_reviewed_scores_csv,
)
from incident_platform.evaluation.score_case_answers import (
    format_draft_scores_csv,
    score_extended_case_attempt,
)

TEST_REVIEW_IDS = ("test-review-1", "test-review-2")


def test_review_records_match_each_expected_answer_and_scenario() -> None:
    assert len(reviewed_answers.CATALOG) == 8 and len(reviewed_answers.PACKAGE.cases) == 48
    authors = {case.author_id for case in reviewed_answers.PACKAGE.cases.values()}
    assert authors == {"case-answer-author"}
    assert {case.annotation_status for case in reviewed_answers.PACKAGE.cases.values()} == {"draft"}
    source = reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2))
    reviewers, executions = set(), set()
    accepted = 0
    for review_id in TEST_REVIEW_IDS:
        raw = source.read_review(review_id)
        assert raw is not None
        review = load_answer_review(raw)
        assert review.review_id == review_id
        assert review.reviewer_id not in authors | reviewers and review.execution_ref not in executions
        reviewers.add(review.reviewer_id)
        executions.add(review.execution_ref)
        assert review.reviewer_kind == "automated" and review.review_policy == "case_answer_checks"
        assert review.rubric_id == CASE_ANSWER_REVIEW_RULE
        keys_by_case = {a.case_id: key for key, a in reviewed_answers.PACKAGE.cases.items()}
        assert {c.case_id for c in review.cases} == keys_by_case.keys()
        for case in review.cases:
            key = keys_by_case[case.case_id]
            answer = reviewed_answers.PACKAGE.cases[key]
            assert case.verdict == "accepted" and set(case.checks) == REQUIRED_CHECKS
            assert case.rationale.strip()
            assert case.answer_sha256 == sha256(reviewed_answers.ANSWER_BYTES[key]).hexdigest()
            assert (
                case.scenario_sha256
                == sha256(reviewed_answers.SCENARIO_BYTES[(answer.scenario_id, answer.scenario_input_id)]).hexdigest()
            )
            accepted += 1
    assert accepted == 96 and len(reviewers) == len(executions) == 2
    assert source.read_review("uninstalled-review") is None


@pytest.mark.parametrize("changed_source", [None, "answer", "scenario"])
def test_actual_quorum_cannot_invent_attempts_or_accept_changed_bytes(
    changed_source: str | None,
) -> None:
    answer, scenarios = dict(reviewed_answers.ANSWER_BYTES), dict(reviewed_answers.SCENARIO_BYTES)
    if changed_source is not None:
        selected = answer if changed_source == "answer" else scenarios
        key = next(iter(selected))
        selected[key] += b"\n"  # Parsed equality does not excuse different original bytes.
    expected = {
        None: "REVIEW_NO_ATTEMPTS",
        "answer": "REVIEW_SOURCE_DIGEST",
        "scenario": "ANSWER_SCENARIO_DIGEST",
    }[changed_source]
    with pytest.raises(ReviewInputError) as failure:
        format_reviewed_scores_csv(
            (),
            catalog=reviewed_answers.CATALOG,
            answer_sources=answer,
            scenario_sources=scenarios,
            review_ids=TEST_REVIEW_IDS,
            review_source=reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2)),
            content_author_ids=frozenset({"case-answer-author"}),
        )
    assert failure.value.code == expected


@pytest.mark.parametrize(
    ("selection", "code"),
    [
        (("test-review-1",), "REVIEW_INDEPENDENCE"),
        (("test-review-1", "test-review-1"), "REVIEW_INDEPENDENCE"),
        (("test-review-1", "uninstalled-review"), "REVIEW_UNAVAILABLE"),
    ],
)
def test_one_review_cannot_approve_an_answer(selection: tuple[str, ...], code: str) -> None:
    with pytest.raises(ReviewInputError) as failure:
        format_reviewed_scores_csv(
            (),
            catalog=reviewed_answers.CATALOG,
            answer_sources=reviewed_answers.ANSWER_BYTES,
            scenario_sources=reviewed_answers.SCENARIO_BYTES,
            review_ids=selection,
            review_source=reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2)),
            content_author_ids=frozenset({"case-answer-author"}),
        )
    assert failure.value.code == code


def test_failed_run_export_keeps_review_links_and_draft_answers() -> None:
    # Use a test failure to check that unscored runs stay in the report.
    attempt = reviewed_answers.attempt(run_id="synthetic-export-check", failure_class="timeout", raw_output=None)
    reviews = reviewed_answers.Source(reviewed_answers.review(1), reviewed_answers.review(2))
    output = format_reviewed_scores_csv(
        [attempt],
        catalog=reviewed_answers.CATALOG,
        answer_sources=reviewed_answers.ANSWER_BYTES,
        scenario_sources=reviewed_answers.SCENARIO_BYTES,
        review_ids=TEST_REVIEW_IDS,
        review_source=reviews,
        content_author_ids=frozenset({"case-answer-author"}),
    )
    rows = list(csv.DictReader(StringIO(output)))
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "timeout" and row["scorable"] == "false"
    assert row["decision_correctness"] == "" and row["annotation_status"] == "draft"
    assert row["review_basis"] == "automated_case_review"
    assert row["report_scope"] == "sample_case_decisions"
    assert row["score_scope"] == "decision_type"
    assert row["review_references"] == ";".join(
        f"{key}:{sha256(raw).hexdigest()}" for key, raw in sorted(reviews.records.items())
    )
    internal = score_extended_case_attempt(reviewed_answers.case(), attempt, catalog=reviewed_answers.CATALOG)
    with pytest.raises(ScoringInputError, match="DRAFT_SCORES_NOT_REPORTABLE"):
        format_draft_scores_csv([internal], include_draft_annotations=False)
