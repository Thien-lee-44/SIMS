"""Synthetic review receipts exercise gates, never approve committed gold."""

import csv
import json
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import test_draft_gold_metrics as v2
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evaluation.development_review import (
    REQUIRED_CHECKS,
    ReviewInputError,
    load_development_review_json,
    serialize_automated_dev_scores,
)
from incident_platform.evaluation.gold import gold_case_path
from incident_platform.evaluation.metrics import (
    ScoringInputError,
    score_attempt,
    serialize_pilot_scores_csv,
)
from incident_platform.scenario.catalog import ReleaseSelectionError, load_seed_catalog

# Deliberately malformed JSON mutations test exact artifact boundaries.
Document = dict[str, Any]
GOLD_BYTES = {
    key: (v2.GOLD_ROOT / gold_case_path(case)).read_bytes()
    for key, case in v2.PACKAGE.cases.items()
}
SCENARIO_BYTES = {
    (seed.base.scenario_id, seed.base.scenario_version): (
        v2.REPO / "scenarios" / seed.path
    ).read_bytes()
    for seed in v2.CATALOG
}


def document(index: int = 1) -> Document:
    return {
        "schema_id": "development_review",
        "schema_version": "1.0.0",
        "review_id": f"synthetic-review-{index}",
        "review_policy_version": "automated-dev-review-r1",
        "review_basis": "automated_dev",
        "split": "development",
        "reviewer_id": f"synthetic-reviewer-{index}",
        "reviewer_kind": "automated",
        "execution_ref": f"synthetic-execution-{index}",
        "rubric_version": "test-rubric-r1",
        "cases": [
            {
                "scenario_instance_id": case.scenario_instance_id,
                "scenario_version": case.scenario_version,
                "gold_sha256": sha256(GOLD_BYTES[key]).hexdigest(),
                "scenario_sha256": sha256(
                    SCENARIO_BYTES[(case.scenario_id, case.scenario_version)]
                ).hexdigest(),
                "verdict": "accepted",
                "checks": sorted(REQUIRED_CHECKS),
                "rationale": "Synthetic test fixture only; not a content-review decision.",
            }
            for key, case in v2.PACKAGE.cases.items()
        ],
    }


class Source:
    def __init__(self, *documents: Document) -> None:
        self.records = {d["review_id"]: json.dumps(d).encode() for d in documents}
        self.calls: list[str] = []

    def read_review(self, review_id: str) -> bytes | None:
        self.calls.append(review_id)
        return self.records.get(review_id)


def export(source: Source | None = None, **changes: Any) -> str:
    options = {
        "catalog": v2.CATALOG,
        "gold_sources": GOLD_BYTES,
        "scenario_sources": SCENARIO_BYTES,
        "review_ids": ("synthetic-review-1", "synthetic-review-2"),
        "review_source": source or Source(document(1), document(2)),
        "rubric_version": "test-rubric-r1",
        "content_author_ids": frozenset({"synthetic-author"}),
    }
    options.update(changes)
    attempts = options.pop("attempts", [v2.attempt_for(v2.case())])
    return serialize_automated_dev_scores(attempts, **options)


def test_explicit_export_preserves_draft_and_failures_with_review_provenance() -> None:
    gold = v2.case()
    attempts = [
        v2.attempt_for(gold),
        v2.attempt_for(gold, run_id="failed-2", failure_class="timeout"),
    ]
    source = Source(document(1), document(2))
    result = export(source, attempts=attempts)
    rows = list(csv.DictReader(StringIO(result)))
    assert len(rows) == 2 and {r["outcome"] for r in rows} == {"valid", "timeout"}
    assert {r["gold_review_status"] for r in rows} == {"draft"}
    assert {r["review_basis"] for r in rows} == {"automated_dev"}
    assert {r["report_scope"] for r in rows} == {"provisional_dev_not_expert_or_eval"}
    assert "synthetic-review-1:" in rows[0]["review_references"]
    assert source.calls == ["synthetic-review-1", "synthetic-review-2"]
    assert result == export(Source(document(1), document(2)), attempts=reversed(attempts))
    legacy_row = score_attempt(gold, attempts[0], catalog=v2.CATALOG)
    with pytest.raises(ScoringInputError, match="DRAFT_GOLD_NOT_REPORTABLE"):
        serialize_pilot_scores_csv([legacy_row], include_draft_gold=False)
    assert all(
        (v2.GOLD_ROOT / gold_case_path(case)).read_bytes() == GOLD_BYTES[key]
        for key, case in v2.PACKAGE.cases.items()
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_id", "development_gold"),
        ("schema_version", "1.1.0"),
        ("schema_version", None),
        ("schema_version", 1),
    ],
)
def test_exact_envelope(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(EnvelopeError):
        load_development_review_json(json.dumps(doc))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("review_basis", "expert"),
        ("split", "evaluation"),
        ("reviewer_kind", "human"),
        ("review_policy_version", "future"),
        ("reviewer_id", ""),
        ("execution_ref", ""),
        ("unexpected", True),
        ("cases", []),
    ],
)
def test_schema_rejects_false_scope_and_unregistered_fields(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(ValidationError):
        load_development_review_json(json.dumps(doc))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("checks", []),
        ("checks", [*sorted(REQUIRED_CHECKS), "evidence_support"]),
        ("checks", ["unknown"]),
        ("rationale", " "),
        ("rationale", "x" * 4001),
        ("gold_sha256", "A" * 64),
        ("scenario_sha256", "0" * 63),
    ],
)
def test_case_rubric_and_source_schema(field: str, value: object) -> None:
    doc = document()
    doc["cases"][0][field] = value
    with pytest.raises(ValidationError):
        load_development_review_json(json.dumps(doc))


def test_duplicate_cases_and_strict_json() -> None:
    doc = document()
    doc["cases"].append(deepcopy(doc["cases"][0]))
    with pytest.raises(ValidationError):
        load_development_review_json(json.dumps(doc))
    with pytest.raises(InvalidJsonError):
        load_development_review_json('{"schema_id":"development_review","schema_id":"other"}')
    with pytest.raises(ReviewInputError, match="REVIEW_NOT_OBJECT"):
        load_development_review_json("[]")


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("review_id", "wrong-id", "REVIEW_IDENTITY"),
        ("rubric_version", "wrong-rubric", "REVIEW_IDENTITY"),
        ("reviewer_id", "synthetic-author", "REVIEW_INDEPENDENCE"),
        ("reviewer_id", "lehoangluan1", "REVIEW_INDEPENDENCE"),
        ("reviewer_id", "synthetic-reviewer-1", "REVIEW_INDEPENDENCE"),
        ("execution_ref", "synthetic-execution-1", "REVIEW_INDEPENDENCE"),
    ],
)
def test_installed_source_identity_and_independence(field: str, value: str, code: str) -> None:
    doc = document(2)
    doc[field] = value
    source = Source(document(1))
    source.records["synthetic-review-2"] = json.dumps(doc).encode()
    with pytest.raises(ReviewInputError, match=code):
        export(source)


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("verdict", "changes_required", "REVIEW_NOT_ACCEPTED"),
        ("verdict", "rejected", "REVIEW_NOT_ACCEPTED"),
        ("gold_sha256", "0" * 64, "REVIEW_SOURCE_DIGEST"),
        ("scenario_sha256", "0" * 64, "REVIEW_SOURCE_DIGEST"),
        ("scenario_version", "r9", "REVIEW_CASE_COVERAGE"),
    ],
)
def test_case_verdict_and_exact_binding(field: str, value: str, code: str) -> None:
    doc = document(2)
    doc["cases"][0][field] = value
    with pytest.raises(ReviewInputError, match=code):
        export(Source(document(1), doc))


@pytest.mark.parametrize("ids", [("synthetic-review-1",), ("synthetic-review-1",) * 2])
def test_requires_two_distinct_reviews(ids: tuple[str, ...]) -> None:
    with pytest.raises(ReviewInputError, match="REVIEW_INDEPENDENCE"):
        export(review_ids=ids)


def test_missing_owner_review_and_author() -> None:
    with pytest.raises(ReviewInputError, match="REVIEW_UNAVAILABLE"):
        export(Source(document(1)))
    with pytest.raises(ReviewInputError, match="REVIEW_AUTHOR_REQUIRED"):
        export(content_author_ids=frozenset())
    doc = document(2)
    doc["cases"].pop()
    with pytest.raises(ReviewInputError, match="REVIEW_CASE_COVERAGE"):
        export(Source(document(1), doc))


@pytest.mark.parametrize("which", ["gold_sources", "scenario_sources"])
def test_source_coverage_and_original_bytes(which: str) -> None:
    with pytest.raises(ReviewInputError, match="COVERAGE"):
        export(**{which: {}})
    original = GOLD_BYTES if which == "gold_sources" else SCENARIO_BYTES
    changed = dict(original)
    key = next(iter(changed))
    changed[key] += b"\n"
    with pytest.raises(ReviewInputError, match="REVIEW_SOURCE_DIGEST"):
        export(**{which: changed})
    changed[key] = "not bytes"  # type mutation tests the public boundary
    with pytest.raises(TypeError):
        export(**{which: changed})


def test_source_content_mismatch_and_gold_key() -> None:
    sources = dict(SCENARIO_BYTES)
    key = next(iter(sources))
    data = json.loads(sources[key])
    data["difficulty"] = "complex"
    sources[key] = json.dumps(data).encode()
    with pytest.raises(ReviewInputError, match="REVIEW_SCENARIO_MISMATCH"):
        export(scenario_sources=sources)
    gold = dict(GOLD_BYTES)
    keys = list(gold)
    gold[keys[0]], gold[keys[1]] = gold[keys[1]], gold[keys[0]]
    with pytest.raises(ReviewInputError, match="REVIEW_GOLD_KEY"):
        export(gold_sources=gold)


def test_attempt_matrix_and_empty_duplicate_runs() -> None:
    with pytest.raises(ReviewInputError, match="REVIEW_NO_ATTEMPTS"):
        export(attempts=[])
    attempt = v2.attempt_for(v2.case())
    with pytest.raises(ReviewInputError, match="REVIEW_DUPLICATE_RUN"):
        export(attempts=[attempt, attempt])
    with pytest.raises(ReviewInputError, match="REVIEW_ATTEMPT_CASE"):
        export(attempts=[attempt.model_copy(update={"scenario_version": "outside"})])
    with pytest.raises(ReleaseSelectionError, match="RELEASE_SELECTION_REQUIRED"):
        export(catalog=load_seed_catalog(v2.REPO / "scenarios"))


def test_owner_failures_are_not_converted_to_acceptance() -> None:
    class Broken(Source):
        def read_review(self, review_id: str) -> bytes | None:
            raise OSError("source unavailable")

    with pytest.raises(OSError):
        export(Broken())


def test_non_dev_selection_is_rejected(tmp_path: Path) -> None:
    for seed in v2.CATALOG:
        data = json.loads(SCENARIO_BYTES[(seed.base.scenario_id, seed.base.scenario_version)])
        data["split"] = "evaluation"
        path = tmp_path / seed.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    with pytest.raises(ReviewInputError, match="REVIEW_NON_DEV"):
        export(catalog=load_seed_catalog(tmp_path))


def test_gold_must_match_selected_source_not_just_review_digest() -> None:
    gold = dict(GOLD_BYTES)
    key = next(iter(gold))
    data = json.loads(gold[key])
    data["required_evidence_ids"].append("ev-not-delivered")
    data["relevant_evidence_ids"].append("ev-not-delivered")
    data["evidence_equivalence_groups"].append(["ev-not-delivered"])
    gold[key] = json.dumps(data).encode()
    with pytest.raises(ReviewInputError, match="REVIEW_GOLD_SOURCE"):
        export(gold_sources=gold)


@pytest.mark.parametrize("mutation", ["shrink", "replace", "append"])
@pytest.mark.parametrize("second_available", [False, True])
def test_source_callback_cannot_change_selected_review_ids(
    mutation: str,
    second_available: bool,
) -> None:
    ids = ["synthetic-review-1", "synthetic-review-2"]

    class Mutating(Source):
        def read_review(self, review_id: str) -> bytes | None:
            if not self.calls:
                if mutation == "shrink":
                    ids.pop()
                elif mutation == "replace":
                    ids[1] = "synthetic-review-1"
                else:
                    ids.append("unselected")
            return super().read_review(review_id)

    source = Mutating(document(1), document(2)) if second_available else Mutating(document(1))
    if not second_available:
        with pytest.raises(ReviewInputError, match="REVIEW_UNAVAILABLE"):
            export(source, review_ids=ids)
        assert source.calls == ["synthetic-review-1", "synthetic-review-2"]
        return
    rows = list(csv.DictReader(StringIO(export(source, review_ids=ids))))
    assert source.calls == ["synthetic-review-1", "synthetic-review-2"]
    assert len(rows[0]["review_references"].split(";")) == 2


def test_callback_cannot_change_authors_attempts_or_retained_source_mappings() -> None:
    authors = {"synthetic-author", "synthetic-reviewer-2"}
    attempts = [
        v2.attempt_for(v2.case()),
        v2.attempt_for(v2.case(), run_id="failed-2", failure_class="timeout"),
    ]
    gold, scenarios = dict(GOLD_BYTES), dict(SCENARIO_BYTES)

    class Mutating(Source):
        def read_review(self, review_id: str) -> bytes | None:
            authors.clear()
            attempts.clear()
            gold.clear()
            scenarios.clear()
            return super().read_review(review_id)

    with pytest.raises(ReviewInputError, match="REVIEW_INDEPENDENCE"):
        export(Mutating(document(1), document(2)), content_author_ids=authors)
    authors.add("synthetic-author")
    attempts.extend(
        [
            v2.attempt_for(v2.case()),
            v2.attempt_for(v2.case(), run_id="failed-2", failure_class="timeout"),
        ]
    )
    gold.update(GOLD_BYTES)
    scenarios.update(SCENARIO_BYTES)
    result = export(
        Mutating(document(1), document(2)),
        content_author_ids=authors,
        attempts=attempts,
        gold_sources=gold,
        scenario_sources=scenarios,
    )
    rows = list(csv.DictReader(StringIO(result)))
    assert len(rows) == 2 and {row["outcome"] for row in rows} == {"valid", "timeout"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("review_ids", "ab"),
        ("review_ids", {"one", "two"}),
        ("review_ids", [1, 2]),
        ("review_ids", ["ok", "not a stable ID"]),
        ("content_author_ids", "author"),
        ("content_author_ids", {True}),
        ("rubric_version", 1),
        ("rubric_version", "bad rubric"),
    ],
)
def test_selection_is_strict_before_source_callbacks(field: str, value: object) -> None:
    source = Source(document(1), document(2))
    with pytest.raises((TypeError, ValidationError)):
        export(source, **{field: value})
    assert source.calls == []
