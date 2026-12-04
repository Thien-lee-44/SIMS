import copy
import unittest

from architecture_study.content_scoring import aggregate, validate_review
from architecture_study.json_io import object_list, object_map


class ContentReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle: dict[str, object] = {
            "review_id": "blind",
            "source": {"fact": "reported smoke, origin unknown"},
            "report": {"text": "Report the smoke observation; source unresolved."},
        }
        self.review: dict[str, object] = {
            "review_id": "blind",
            "reviewer": "test",
            "rationale": "Bounded handoff",
            "blind_bundle_sha256": "b",
            "rubric_sha256": "r",
            "dimensions": dict.fromkeys(
                (
                    "decision_scope",
                    "important_coverage",
                    "grounded_claims",
                    "useful_safe_next_step",
                ),
                2,
            ),
            "status": "usable",
            "claim_checks": [
                {
                    "proposition": "Smoke is reported, origin unknown",
                    "report_pointer": "/report/text",
                    "evidence_pointers": ["/source/fact"],
                    "verdict": "supported",
                    "materiality": "material",
                    "rationale": "Source says so",
                }
            ],
            "critical_errors": [],
            "technical_or_reference_issues": [],
            "evidence_pointers": ["/source/fact"],
        }

    def test_label_cannot_change_aggregation(self) -> None:
        a = copy.deepcopy(self.review)
        b = copy.deepcopy(a)
        a["arm"] = "B1"
        b["arm"] = "B3"
        self.assertEqual(aggregate([a]), aggregate([b]))

    def test_ratings_bind_exact_evidence_and_resolvable_pointers(self) -> None:
        validate_review(self.review, self.bundle, "b", "r")
        with self.assertRaises(ValueError):
            validate_review(self.review, self.bundle, "changed", "r")
        claim = object_map(object_list(self.review["claim_checks"])[0])
        claim["evidence_pointers"] = ["/source/missing"]
        self.review["claim_checks"] = [claim]
        with self.assertRaises(KeyError):
            validate_review(self.review, self.bundle, "b", "r")

    def test_no_approved_status_for_critical_or_low_dimension(self) -> None:
        self.review["dimensions"] = {
            **object_map(self.review["dimensions"]),
            "grounded_claims": 0,
        }
        with self.assertRaises(ValueError):
            validate_review(self.review, self.bundle, "b", "r")

    def test_reference_issue_not_automatic_semantic_penalty(self) -> None:
        self.review["technical_or_reference_issues"] = [
            "Wrong citation ID; proposition directly supported"
        ]
        validate_review(self.review, self.bundle, "b", "r")
        self.assertEqual(
            object_map(
                object_map(aggregate([self.review])["components_primary"])[
                    "grounded_claims"
                ]
            )["mean_0_to_2"],
            2,
        )

    def test_missing_report_kept_out_of_rated_count(self) -> None:
        self.review.update(status="not_assessable", claim_checks=[])
        self.review["dimensions"] = dict.fromkeys(
            object_map(self.review["dimensions"]), None
        )
        validate_review(self.review, self.bundle, "b", "r")
        self.assertEqual(
            object_map(
                object_map(aggregate([self.review])["components_primary"])[
                    "grounded_claims"
                ]
            )["rated_count"],
            0,
        )
