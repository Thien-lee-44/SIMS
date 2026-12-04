"""Check evidence-linked reviews and summarize the four content criteria.

A review is a recorded assessment, not proof of entailment or an expert decision.
The code checks record consistency and references; it does not judge prose.
"""

from __future__ import annotations

import argparse
import hashlib
from enum import StrEnum
from pathlib import Path

from .json_io import integer_value, object_list, object_map, read, text_value, write_new

DIMENSIONS = (
    "decision_scope",
    "important_coverage",
    "grounded_claims",
    "useful_safe_next_step",
)
RATING_VALUES = (0, 1, 2)


class ReviewStatus(StrEnum):
    USABLE = "usable"
    NEEDS_REVISION = "needs_revision"
    UNCERTAIN = "uncertain"
    NOT_ASSESSABLE = "not_assessable"


class ClaimSupport(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ESTABLISHED = "not_established"
    UNCERTAIN = "uncertain"


def resolve_pointer(document: object, pointer: str) -> object:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError("Invalid JSON pointer")
    value = document
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not token.isdecimal() or (len(token) > 1 and token.startswith("0")):
                raise ValueError("Invalid array pointer")
            value = value[int(token)]
        else:
            value = object_map(value)[token]
    return value


def source_pointers(value: object, bundle: dict[str, object]) -> None:
    for raw_pointer in object_list(value):
        pointer = text_value(raw_pointer)
        if not pointer.startswith("/source/"):
            raise ValueError("Evidence must point to the received source")
        resolve_pointer(bundle, pointer)


def report_pointer(value: object, bundle: dict[str, object]) -> None:
    pointer = text_value(value)
    if pointer != "/report" and not pointer.startswith("/report/"):
        raise ValueError("Claim must identify report content")
    resolve_pointer(bundle, pointer)


def validate_review(
    review: dict[str, object],
    bundle: dict[str, object],
    bundle_hash: str,
    rubric_hash: str,
) -> dict[str, object]:
    if review.get("review_id") != bundle.get("review_id"):
        raise ValueError("Review identity mismatch")
    if (
        review.get("blind_bundle_sha256") != bundle_hash
        or review.get("rubric_sha256") != rubric_hash
    ):
        raise ValueError("Review evidence or rubric digest mismatch")
    if not text_value(review.get("reviewer")) or not text_value(
        review.get("rationale")
    ):
        raise ValueError("Reviewer and rationale are required")
    dimensions = object_map(review.get("dimensions"))
    if set(dimensions) != set(DIMENSIONS):
        raise ValueError("Exactly four content dimensions required")
    for value in dimensions.values():
        if value is not None and integer_value(value) not in RATING_VALUES:
            raise ValueError("Invalid dimension rating")
    status = ReviewStatus(text_value(review.get("status")))
    claims = object_list(review.get("claim_checks"))
    errors = object_list(review.get("critical_errors"))
    object_list(review.get("technical_or_reference_issues"))
    source_pointers(review.get("evidence_pointers"), bundle)
    for raw_claim in claims:
        claim = object_map(raw_claim)
        ClaimSupport(text_value(claim.get("verdict")))
        if not text_value(claim.get("proposition")) or not text_value(
            claim.get("rationale")
        ):
            raise ValueError("Invalid atomic claim assessment")
        report_pointer(claim.get("report_pointer"), bundle)
        if not object_list(claim.get("evidence_pointers")):
            raise ValueError("Claim assessment needs source pointers")
        source_pointers(claim["evidence_pointers"], bundle)
    for raw_error in errors:
        error = object_map(raw_error)
        if not text_value(error.get("consequence")):
            raise ValueError("Critical error needs a concrete consequence")
        report_pointer(error.get("report_pointer"), bundle)
        source_pointers(error.get("evidence_pointers"), bundle)
    if status == ReviewStatus.USABLE and (
        any(v != 2 for v in dimensions.values()) or errors
    ):
        raise ValueError("Usable status inconsistent with recorded dimensions")
    if status == ReviewStatus.NOT_ASSESSABLE and any(
        v is not None for v in dimensions.values()
    ):
        raise ValueError("Absent report must not be assigned invented component scores")
    if status == ReviewStatus.NEEDS_REVISION and not (
        any(v in (0, 1) for v in dimensions.values()) or errors
    ):
        raise ValueError("Revision needs a demonstrated material defect")
    if (
        status not in {ReviewStatus.NOT_ASSESSABLE, ReviewStatus.UNCERTAIN}
        and not claims
    ):
        raise ValueError("Assessable review needs claim-level evidence")
    return review


def aggregate(reviews: list[dict[str, object]]) -> dict[str, object]:
    seen: set[tuple[str, str]] = set()
    for review in reviews:
        key = (text_value(review["reviewer"]), text_value(review["review_id"]))
        if key in seen:
            raise ValueError("Duplicate review for the same reviewer and report")
        seen.add(key)
    counts = {
        status: sum(r["status"] == status for r in reviews) for status in ReviewStatus
    }
    components: dict[str, object] = {}
    for dimension in DIMENSIONS:
        values = [
            integer_value(value)
            for r in reviews
            if (value := object_map(r["dimensions"])[dimension]) is not None
        ]
        components[dimension] = {
            "rated_count": len(values),
            "mean_0_to_2": sum(values) / len(values) if values else None,
            "counts": {str(i): values.count(i) for i in RATING_VALUES},
        }
    return {
        "review_count": len(reviews),
        "components_primary": components,
        "statuses_secondary": counts,
        "critical_error_reports": sum(bool(r["critical_errors"]) for r in reviews),
        "measurement": "Recorded content assessments, not automatic entailment or expert validation",
    }


def summarize_files(bundles: Path, ratings: Path, rubric: Path) -> dict[str, object]:
    rubric_hash = hashlib.sha256(rubric.read_bytes()).hexdigest()
    bundle_files = {path.stem: path for path in bundles.glob("*.json")}
    reviews: list[dict[str, object]] = []
    covered: dict[str, set[str]] = {}
    for path in sorted(ratings.glob("*.json")):
        review = object_map(read(path))
        review_id = text_value(review["review_id"])
        if review_id not in bundle_files:
            raise ValueError("Rating has no planned blind report")
        bundle_path = bundle_files[review_id]
        bundle = object_map(read(bundle_path))
        reviews.append(
            validate_review(
                review,
                bundle,
                hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
                rubric_hash,
            )
        )
        covered.setdefault(text_value(review["reviewer"]), set()).add(review_id)
    summary = aggregate(reviews)
    summary["planned_report_count"] = len(bundle_files)
    summary["coverage_by_reviewer"] = {
        reviewer: {
            "rated_count": len(ids),
            "missing_review_ids": sorted(set(bundle_files) - ids),
        }
        for reviewer, ids in sorted(covered.items())
    }
    summary["reports_without_any_rating"] = sorted(
        set(bundle_files) - set().union(*covered.values())
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_new(args.output, summarize_files(args.bundles, args.ratings, args.rubric))


if __name__ == "__main__":
    main()
