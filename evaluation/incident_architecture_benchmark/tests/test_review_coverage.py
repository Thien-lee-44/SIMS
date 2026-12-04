"""Review copies cannot inflate coverage; unrated reports remain visible."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from architecture_study.content_scoring import DIMENSIONS, summarize_files
from architecture_study.json_io import write_new


class CoverageTests(unittest.TestCase):
    def test_duplicate_rating_rejected_and_missing_report_counted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundles, ratings = root / "bundles", root / "ratings"
            rubric = root / "rubric.json"
            rubric_hash = write_new(rubric, {"criteria": list(DIMENSIONS)})
            bundle = {
                "review_id": "reported_condition",
                "source": {"fact": "Smoke was reported."},
                "report": {
                    "text": "Source is not identified; report the smoke observation."
                },
            }
            bundle_hash = write_new(bundles / "reported_condition.json", bundle)
            write_new(
                bundles / "missing_report.json",
                {**bundle, "review_id": "missing_report"},
            )
            review = {
                "review_id": "reported_condition",
                "reviewer": "reader",
                "rationale": "Test",
                "blind_bundle_sha256": bundle_hash,
                "rubric_sha256": rubric_hash,
                "dimensions": dict.fromkeys(DIMENSIONS, None),
                "status": "uncertain",
                "claim_checks": [],
                "critical_errors": [],
                "technical_or_reference_issues": [],
                "evidence_pointers": ["/source/fact"],
            }
            write_new(ratings / "assessment.json", review)
            result = summarize_files(bundles, ratings, rubric)
            self.assertEqual(result["planned_report_count"], 2)
            self.assertEqual(result["reports_without_any_rating"], ["missing_report"])
            write_new(ratings / "copied_assessment.json", review)
            with self.assertRaisesRegex(ValueError, "Duplicate review"):
                summarize_files(bundles, ratings, rubric)
