"""Check scoring and source links for the reviewed case set."""

import csv
import json
import os
import shutil
from collections import Counter
from dataclasses import fields, replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.baselines import B1
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, INFORMATION_REQUIRED
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evaluation.case_answer_files import (
    CASE_ANSWER_KIND,
    SourceCheckedCaseAnswer,
    case_answer_source_issues,
    expected_answer_path,
    load_source_checked_answer_json,
    load_source_checked_answers,
    parse_source_checked_answer,
)
from incident_platform.evaluation.case_review import (
    REQUIRED_CHECKS,
    ReviewInputError,
)
from incident_platform.evaluation.metrics import RunToScore, ScoringInputError
from incident_platform.evaluation.read_expected_answers import (
    AnswerSetError,
    ExpectedAnswerError,
)
from incident_platform.evaluation.review_case_answers import (
    CASE_ANSWER_REVIEW_RULE,
    format_reviewed_scores_csv,
)
from incident_platform.evaluation.score_case_answers import (
    CASE_ANSWER_METRIC_RULE,
    CaseAnswerScore,
    format_draft_scores_csv,
    score_extended_case_attempt,
)
from incident_platform.output.model import STATUS_FOR_RECOMMENDED_DECISION, RecommendedDecision
from incident_platform.scenario.case_sets import (
    EXTENDED_CASE_SET,
    REPORTS_WITH_COPIES,
    STANDARD_CASE_SET,
    select_case_set,
)
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
    parse_scenario,
)
from incident_platform.scenario.variants import generate_variant

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "evaluation/expected_answers"
CATALOG = select_case_set(
    load_seed_catalog(REPO / "scenarios"), name=EXTENDED_CASE_SET,
)
PACKAGE = load_source_checked_answers(ROOT, CATALOG)
ANSWER_BYTES = PACKAGE.case_bytes
SCENARIO_BYTES = {
    (s.base.scenario_id, s.base.scenario_input_id): (REPO / "scenarios" / s.file_path).read_bytes()
    for s in CATALOG
}
# Deliberately malformed JSON exercises strict validation, not static type correctness.
Document = dict[str, Any]


def case(sid: str = "smoke_near_power_panel", condition: str = "duplicate") -> SourceCheckedCaseAnswer:
    return PACKAGE.case_for(
        f"{sid}.{condition}",
        REPORTS_WITH_COPIES,
    )


def document() -> Document:
    return case().model_dump(mode="json")


def sample_output_text(
    answer: SourceCheckedCaseAnswer,
    *,
    run_id: str = "run-1",
    decision: RecommendedDecision | None = None,
    cite: tuple[str, ...] | None = None,
    conflicts: list[dict[str, object]] | None = None,
    missing: bool | None = None,
) -> str:
    """Build output with the expected decision by default."""
    chosen = decision or answer.expected_decision
    cited = cite if cite is not None else answer.required_evidence_ids
    if conflicts is None:
        conflicts = [
            {
                "conflict_id": f"model-conflict-{index}",
                "propositions": ["One reading.", "Another reading."],
                "evidence_refs": [
                    {"evidence_id": e} for e in (*item.evidence_ids_a, *item.evidence_ids_b)
                ],
            }
            for index, item in enumerate(answer.expected_conflicts)
        ]
    wants_missing = answer.expects_missing_information if missing is None else missing
    document = {
        "schema_id": "report_output",
        "run_id": run_id,
        "incident_id": f"inc-{answer.scenario_id}",
        "state_version": None,
        "assessment": {
            "summary": "Assessment.",
            "claims": [
                {
                    "claim_id": "claim-1",
                    "statement": "Claim.",
                    "evidence_refs": [{"evidence_id": e} for e in cited],
                }
            ],
        },
        "recommended_decision": chosen,
        "proposed_actions": (
            [
                {
                    "action_id": "action-1",
                    "description": "Action.",
                    "evidence_refs": [],
                    "sop_refs": [],
                    "digital_twin_refs": [],
                }
            ]
            if chosen == "recommend_action"
            else []
        ),
        "unresolved_conflicts": conflicts,
        "mandatory_missing_information": (
            [
                {
                    "missing_information_id": "missing-1",
                    "question": "What is missing?",
                    "required_by": "Procedure.",
                    "evidence_refs": [],
                }
            ]
            if wants_missing
            else []
        ),
        "outcome": {
            "status": STATUS_FOR_RECOMMENDED_DECISION[chosen],
            "reason": "Reason.",
            "operator_decision_requested": "Decide?" if chosen == HUMAN_HANDOFF else None,
        },
    }
    return json.dumps(document)


def attempt(answer: SourceCheckedCaseAnswer | None = None, **changes: Any) -> RunToScore:
    answer = answer or case()
    seed = CATALOG.find(answer.scenario_id, answer.scenario_input_id)
    assert seed is not None
    instance = generate_variant(seed.base, answer.evidence_variant).instance
    run_id = changes.get("run_id", "run-1")
    values = {
        "run_id": run_id,
        "retry_of_run_id": None,
        "suite_id": "test-suite",
        "batch_id": "test-batch",
        "config_id": "test-config",
        "configuration": B1,
        "config_hash": None,
        "comparison_inputs_hash": None,
        "scenario_id": answer.scenario_id,
        "scenario_input_id": answer.scenario_input_id,
        "scenario_instance_id": answer.scenario_instance_id,
        "evidence_variant": answer.evidence_variant,
        "repetition_index": 1,
        "incident_id": f"inc-{answer.scenario_id}",
        "state_version": None,
        "delivered_evidence_ids": frozenset(e.evidence_input.evidence_id for e in instance.events),
        "failure_class": None,
        "raw_output": sample_output_text(answer, run_id=run_id),
        "max_raw_output_chars": 20000,
        "duration_ms": None,
        "provider_latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "agent_calls": None,
        "llm_calls": None,
        "tool_calls": None,
        "retrieval_calls": None,
    }
    values.update(changes)
    return RunToScore.model_validate(values)


def review(index: int) -> Document:
    return {
        "schema_id": "case_answer_review",
        "review_id": f"test-review-{index}",
        "review_policy": "case_answer_checks",
        "reviewer_id": f"test-reviewer-{index}",
        "reviewer_kind": "automated",
        "execution_ref": f"test-execution-{index}",
        "rubric_id": CASE_ANSWER_REVIEW_RULE,
        "cases": [
            {
                "case_id": g.case_id,
                "answer_sha256": sha256(ANSWER_BYTES[k]).hexdigest(),
                "scenario_sha256": sha256(
                    SCENARIO_BYTES[(g.scenario_id, g.scenario_input_id)]
                ).hexdigest(),
                "verdict": "accepted",
                "checks": sorted(REQUIRED_CHECKS),
                "rationale": "Sample note for the case review checks.",
            }
            for k, g in PACKAGE.cases.items()
        ],
    }


class Source:
    def __init__(self, *documents: Document) -> None:
        self.records = {d["review_id"]: json.dumps(d).encode() for d in documents}

    def read_review(self, review_id: str) -> bytes | None:
        return self.records.get(review_id)


def export(**changes: Any) -> str:
    options = {
        "catalog": CATALOG,
        "answer_sources": ANSWER_BYTES,
        "scenario_sources": SCENARIO_BYTES,
        "review_ids": ("test-review-1", "test-review-2"),
        "review_source": Source(review(1), review(2)),
        "content_author_ids": frozenset({"case-answer-author"}),
    }
    options.update(changes)
    attempts = options.pop("attempts", [attempt()])
    return format_reviewed_scores_csv(attempts, **options)


def test_homogeneous_full_matrix_and_authored_class_support() -> None:
    assert len(PACKAGE.cases) == 48
    assert Counter(g.expected_decision for g in PACKAGE.cases.values()) == {
        "recommend_action": 10,
        HUMAN_HANDOFF: 19,
        "request_information": 19,
    }
    assert sum(g.expects_missing_information for g in PACKAGE.cases.values()) == 37
    assert sum(bool(g.expected_conflicts) for g in PACKAGE.cases.values()) == 8
    for key, answer in PACKAGE.cases.items():
        assert answer.schema_id == "case_answer_with_sources"
        assert answer.annotation_status == "draft" and answer.author_kind == "automated"
        assert (
            answer.source_scenario_sha256
            == sha256(SCENARIO_BYTES[(answer.scenario_id, answer.scenario_input_id)]).hexdigest()
        )
        assert not case_answer_source_issues(answer, CATALOG)
        assert load_source_checked_answer_json(ANSWER_BYTES[key]) == answer
        assert (
            "reviewer_id" not in SourceCheckedCaseAnswer.model_fields
            and "review_status" not in SourceCheckedCaseAnswer.model_fields
        )


@pytest.mark.parametrize("answer", list(PACKAGE.cases.values()), ids=lambda answer: expected_answer_path(answer).removesuffix(".json"))
def test_every_case_scores_hand_authored_expected_response(answer: SourceCheckedCaseAnswer) -> None:
    row = score_extended_case_attempt(answer, attempt(answer), catalog=CATALOG)
    assert row.decision_correctness == row.evidence_grounding_recall == 1.0
    assert (
        row.conflict_precision
        == row.conflict_recall
        == row.missing_information_detection_correct
        == 1.0
    )
    assert (
        row.scoring_rule == CASE_ANSWER_METRIC_RULE
        and row.score_scope == "decision_type"
    )
    assert row.answer_kind == CASE_ANSWER_KIND
    assert row.annotation_status == "draft" and row.duration_ms is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "unexpected_format"),
        ("schema_version", None),
        ("schema_version", 3),
        ("schema_id", "scenario_base"),
    ],
)
def test_answer_reader_rejects_numbered_fields_or_the_wrong_kind(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(ExpectedAnswerError):
        parse_source_checked_answer(doc)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answer_revision", "unexpected-answer-set"),
        ("annotation_status", "approved"),
        ("task_profile", "full-sop-response"),
        ("reviewer_id", "Thien-lee-44"),
        ("review_status", "reviewed"),
        ("author_kind", "human"),
        ("source_scenario_sha256", "x"),
        ("earlier_answer_sha256", "x"),
        ("answer_reason", " "),
        ("case_id", "wrong"),
        ("expects_missing_information", 0),
        ("required_evidence_ids", ["not-relevant"]),
        ("evidence_equivalence_groups", []),
        ("expected_end_status", "final_recommendation"),
    ],
)
def test_answer_set_rejects_invalid_source_and_review_details(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(ExpectedAnswerError):
        parse_source_checked_answer(doc)


def test_rejects_duplicate_fields_arrays_and_answers_without_a_kind() -> None:
    with pytest.raises(InvalidJsonError):
        load_source_checked_answer_json(
            '{"schema_id":"expected_case_answer","schema_id":"expected_case_answer"}'
        )
    with pytest.raises(ExpectedAnswerError):
        parse_source_checked_answer([])
    doc = document()
    del doc["schema_id"]
    with pytest.raises(ExpectedAnswerError):
        parse_source_checked_answer(doc)


def test_current_answer_files_use_the_case_and_evidence_names() -> None:
    assert {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*.json")} == {
        expected_answer_path(case) for case in PACKAGE.cases.values()
    }
    with pytest.raises(EnvelopeError):
        load_scenario_base_json(next(iter(ANSWER_BYTES.values())))


def test_scenario_rejects_expected_answer_fields() -> None:
    answer = case(condition="conflicting")
    seed = CATALOG.find(answer.scenario_id, answer.scenario_input_id)
    assert seed is not None
    scenario = dump_scenario(generate_variant(seed.base, answer.evidence_variant).instance)
    answer_data = answer.model_dump(mode="json")
    for field in ("expected_decision", "expected_conflicts", "relevant_evidence_ids"):
        with pytest.raises(ScenarioValidationError) as caught:
            parse_scenario({**scenario, field: answer_data[field]})
        assert any(issue.code == "extra_forbidden" for issue in caught.value.violations)


@pytest.mark.parametrize("entry", ["symlink", "pipe"])
def test_answer_reader_rejects_links_and_pipes(tmp_path: Path, entry: str) -> None:
    answers = tmp_path / "answers"
    shutil.copytree(ROOT, answers)
    path = answers / expected_answer_path(case())
    path.unlink()
    if entry == "symlink":
        other = tmp_path / "answer.json"
        other.write_bytes(ANSWER_BYTES[(case().scenario_instance_id, case().scenario_input_id)])
        path.symlink_to(other)
    else:
        os.mkfifo(path)
    with pytest.raises(AnswerSetError):
        load_source_checked_answers(answers, CATALOG)


@pytest.mark.parametrize(
    "kind",
    ["missing", "foreign", "bad_json", "wrong_path", "unknown_case", "bad_partition"],
)
def test_package_rejects_incomplete_or_invalid_answers(tmp_path: Path, kind: str) -> None:
    dest = tmp_path / "answers"
    shutil.copytree(ROOT, dest)
    path = next(dest.rglob("*.json"))
    if kind == "missing":
        path.unlink()
    elif kind == "foreign":
        (dest / "foreign.json").write_text('{"schema_id":"scenario_definition","schema_version":"unexpected_format"}')
    elif kind == "bad_json":
        path.write_text("{")
    elif kind == "wrong_path":
        path.rename(path.with_name("wrong-answer.json"))
    elif kind == "unknown_case":
        doc = json.loads(path.read_bytes())
        doc.update(scenario_id="other", scenario_instance_id=f"other.{doc['evidence_variant']}")
        path.unlink()
        target = path
        target.write_text(json.dumps(doc))
    elif kind == "bad_partition":
        doc = json.loads(path.read_bytes())
        doc["evidence_equivalence_groups"].append(["not-delivered"])
        path.write_text(json.dumps(doc))
    with pytest.raises(AnswerSetError):
        load_source_checked_answers(dest, CATALOG)


def test_missing_root_catalog_and_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(AnswerSetError):
        load_source_checked_answers(tmp_path / "absent", CATALOG)
    with pytest.raises(ExpectedAnswerError):
        load_source_checked_answers(ROOT, select_case_set(CATALOG, name=STANDARD_CASE_SET))
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        if path.name == "all_reports.json":
            raise OSError("synthetic inaccessible")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(AnswerSetError) as error:
        load_source_checked_answers(ROOT, CATALOG)
    assert any(p.code == "UNREADABLE_FILE" for p in error.value.problems)


@pytest.mark.parametrize("failure", ["timeout", "provider_error", "cancelled", "invalid_output"])
def test_scoring_keeps_failed_attempts_without_counting_them_as_scorable(failure: str) -> None:
    row = score_extended_case_attempt(case(), attempt(failure_class=failure, raw_output=None), catalog=CATALOG)
    assert row.outcome == failure and not row.scorable and row.decision_correctness is None
    assert row.validator_id is None


def test_output_validation_and_pair_rejections() -> None:
    answer = case()
    with pytest.raises(ScoringInputError, match="ANSWER_CONTEXT_REQUIRED"):
        score_extended_case_attempt(answer, attempt())
    with pytest.raises(ScoringInputError, match="ANSWER_ATTEMPT_MISMATCH"):
        score_extended_case_attempt(answer, attempt(scenario_input_id="other"), catalog=CATALOG)
    with pytest.raises(ScoringInputError, match="VALIDATION_DISAGREEMENT"):
        score_extended_case_attempt(answer, attempt(raw_output="{}"), catalog=CATALOG)
    row = score_extended_case_attempt(
        answer, attempt(raw_output="{}", failure_class="invalid_output"), catalog=CATALOG
    )
    assert not row.scorable and row.violation_codes and row.validator_id
    with pytest.raises(ScoringInputError, match="DRAFT_SCORES_NOT_REPORTABLE"):
        format_draft_scores_csv([row], include_draft_annotations=False)
    with pytest.raises(ScoringInputError, match="ANSWER_METRIC_RULE_MISMATCH"):
        format_draft_scores_csv(
            [replace(row, scoring_rule="other_rule")], include_draft_annotations=True
        )
    with pytest.raises(ScoringInputError, match="DUPLICATE_RUN_ID"):
        format_draft_scores_csv([row, row], include_draft_annotations=True)


def test_equivalence_and_irrelevant_precision() -> None:
    answer = case()
    pair = next(g for g in answer.evidence_equivalence_groups if len(g) == 2)
    original = next(e for e in pair if e in answer.required_evidence_ids)
    copy = next(e for e in pair if e != original)
    citations = tuple(copy if e == original else e for e in answer.required_evidence_ids)
    row = score_extended_case_attempt(
        answer, attempt(raw_output=sample_output_text(answer, cite=citations)), catalog=CATALOG
    )
    assert row.evidence_grounding_recall == 1
    stale = case(condition="stale_irrelevant")
    irrelevant = next(
        e
        for g in stale.evidence_equivalence_groups
        for e in g
        if e not in stale.relevant_evidence_ids
    )
    row = score_extended_case_attempt(
        stale,
        attempt(
            stale,
            raw_output=sample_output_text(stale, cite=(*stale.required_evidence_ids, irrelevant)),
        ),
        catalog=CATALOG,
    )
    assert row.evidence_grounding_precision == pytest.approx(3 / 4)


def test_report_requires_installed_quorum_and_keeps_draft() -> None:
    rows = list(
        csv.DictReader(
            StringIO(
                export(
                    attempts=[
                        attempt(),
                        attempt(run_id="failed", failure_class="timeout", raw_output=None),
                    ]
                )
            )
        )
    )
    assert {r["outcome"] for r in rows} == {"valid", "timeout"}
    assert {r["annotation_status"] for r in rows} == {"draft"}
    assert all("test-review-2:" in r["review_references"] for r in rows)
    assert all(r["review_rubric_id"] == CASE_ANSWER_REVIEW_RULE for r in rows)
    score_fields = tuple(field.name for field in fields(CaseAnswerScore))
    assert tuple(rows[0]) == (*score_fields,
        "review_basis", "review_policy", "review_rubric_id",
        "review_references", "report_scope",
    )
    with pytest.raises(ReviewInputError, match="REVIEW_UNAVAILABLE"):
        export(review_source=Source())
    with pytest.raises(ReviewInputError, match="REVIEW_INDEPENDENCE"):
        export(review_ids=["test-review-1"])
    with pytest.raises(ReviewInputError, match="REVIEW_NO_ATTEMPTS"):
        export(attempts=[])
    with pytest.raises(ReviewInputError, match="REVIEW_DUPLICATE_RUN"):
        export(attempts=[attempt(), attempt()])


@pytest.mark.parametrize(
    "kind",
    [
        "author",
        "same_reviewer",
        "same_execution",
        "rubric",
        "digest",
        "scenario_digest",
        "coverage",
        "rejected",
    ],
)
def test_review_rejects_invalid_author_or_source_links(kind: str) -> None:
    a, b = review(1), review(2)
    if kind == "author":
        a["reviewer_id"] = "case-answer-author"
    elif kind == "same_reviewer":
        b["reviewer_id"] = a["reviewer_id"]
    elif kind == "same_execution":
        b["execution_ref"] = a["execution_ref"]
    elif kind == "rubric":
        a["rubric_id"] = "old-rubric"
    elif kind == "digest":
        a["cases"][0]["answer_sha256"] = "0" * 64
    elif kind == "scenario_digest":
        a["cases"][0]["scenario_sha256"] = "0" * 64
    elif kind == "coverage":
        a["cases"].pop()
    else:
        a["cases"][0]["verdict"] = "changes_required"
    with pytest.raises(ReviewInputError):
        export(review_source=Source(a, b))


@pytest.mark.parametrize(
    "kind",
    [
        "missing_answer",
        "missing_source",
        "source_changed",
        "answer_key",
        "answer_source",
        "answer_digest",
        "mutable_bytes",
    ],
)
def test_scoring_rejects_answer_sources_that_do_not_match(kind: str) -> None:
    answer = dict(ANSWER_BYTES)
    source = dict(SCENARIO_BYTES)
    key = next(iter(answer))
    skey = next(iter(source))
    if kind == "missing_answer":
        answer.pop(key)
    elif kind == "missing_source":
        source.pop(skey)
    elif kind == "source_changed":
        doc = json.loads(source[skey])
        doc["events"][1]["evidence_input"]["payload"]["extra"] = "changed"
        source[skey] = json.dumps(doc).encode()
    elif kind == "answer_key":
        other = next(k for k in answer if k != key)
        answer[key] = answer[other]
    elif kind == "answer_source":
        doc = json.loads(answer[key])
        doc["evidence_equivalence_groups"].append(["foreign"])
        answer[key] = json.dumps(doc).encode()
    elif kind == "answer_digest":
        doc = json.loads(answer[key])
        doc["source_scenario_sha256"] = "0" * 64
        answer[key] = json.dumps(doc).encode()
    else:
        answer[key] = bytearray(answer[key])
    with pytest.raises((ReviewInputError, TypeError)):
        export(answer_sources=answer, scenario_sources=source)


def test_mutation_during_installed_callback_cannot_shrink_quorum_or_rebind_sources() -> None:
    ids = ["test-review-1", "test-review-2"]
    answer = dict(ANSWER_BYTES)
    source = dict(SCENARIO_BYTES)

    class MutatingSource(Source):
        def read_review(self, review_id: str) -> bytes | None:
            ids.clear()
            answer.clear()
            source.clear()
            return super().read_review(review_id)

    rows = list(
        csv.DictReader(
            StringIO(
                export(
                    review_ids=ids,
                    answer_sources=answer,
                    scenario_sources=source,
                    review_source=MutatingSource(review(1), review(2)),
                )
            )
        )
    )
    assert (
        "test-review-1:" in rows[0]["review_references"]
        and "test-review-2:" in rows[0]["review_references"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"review_ids": "test-review-1"},
        {"review_ids": [1, 2]},
        {"content_author_ids": ["author"]},
        {"content_author_ids": frozenset()},
    ],
)
def test_answer_set_selection_rejects_invalid_options(changes: Document) -> None:
    with pytest.raises((TypeError, ValidationError, ReviewInputError)):
        export(**changes)


def test_scenario_inputs_do_not_carry_reviewed_answers() -> None:
    for raw in SCENARIO_BYTES.values():
        assert (
            b"case_answer_with_sources" not in raw
            and b"expected_decision" not in raw
            and b"answer_reason" not in raw
        )


@pytest.mark.parametrize(
    "kind",
    [
        "overlap",
        "pair_count",
        "missing_group",
        "conflict_relevance",
        "final_unresolved",
        "request_without_missing",
    ],
)
def test_expected_answer_rejects_changes_to_required_values(kind: str) -> None:
    doc = document()
    if kind == "overlap":
        doc["evidence_equivalence_groups"].append(doc["evidence_equivalence_groups"][0])
    elif kind == "pair_count":
        doc["evidence_equivalence_groups"] = [
            [e] for group in doc["evidence_equivalence_groups"] for e in group
        ]
    elif kind == "missing_group":
        doc["evidence_equivalence_groups"] = [
            g
            for g in doc["evidence_equivalence_groups"]
            if doc["required_evidence_ids"][-1] not in g
        ]
    elif kind == "conflict_relevance":
        doc["expected_conflicts"] = [
            {"conflict_id": "bad", "evidence_ids_a": ["absent-a"], "evidence_ids_b": ["absent-b"]}
        ]
    elif kind == "final_unresolved":
        doc.update(expected_decision="recommend_action", expected_end_status="final_recommendation")
    else:
        doc.update(
            expected_decision="request_information",
            expected_end_status=INFORMATION_REQUIRED,
            expects_missing_information=False,
        )
    with pytest.raises(ExpectedAnswerError):
        parse_source_checked_answer(doc)


def test_expected_answer_rejects_inconsistent_sources_and_citations() -> None:
    answer = case()
    wrong = answer.model_copy(update={"scenario_input_id": "unknown"})
    assert case_answer_source_issues(wrong, CATALOG)
    wrong = answer.model_copy(update={"case_id": "other"})
    assert case_answer_source_issues(wrong, CATALOG)
    doc = document()
    doc["required_evidence_ids"].append("foreign")
    doc["relevant_evidence_ids"].append("foreign")
    doc["evidence_equivalence_groups"].append(["foreign"])
    wrong = parse_source_checked_answer(doc)
    assert any(
        v.code == "ANSWER_EVIDENCE_NOT_DELIVERED" for v in case_answer_source_issues(wrong, CATALOG)
    )
    with pytest.raises(ExpectedAnswerError):
        score_extended_case_attempt(wrong, attempt(), catalog=CATALOG)
    delivered = attempt().delivered_evidence_ids | {"foreign"}
    with pytest.raises(ScoringInputError, match="ANSWER_EQUIVALENCE_CITATION_UNKNOWN"):
        score_extended_case_attempt(
            answer,
            attempt(
                delivered_evidence_ids=delivered,
                raw_output=sample_output_text(answer, cite=("foreign",)),
            ),
            catalog=CATALOG,
        )
    with pytest.raises(ReviewInputError, match="REVIEW_ATTEMPT_CASE"):
        export(attempts=[attempt(scenario_input_id="unknown")])
