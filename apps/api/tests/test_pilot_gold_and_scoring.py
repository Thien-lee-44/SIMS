"""DEV8 exact-version boundaries; synthetic answers/receipts are tests, not reviews."""

import ast
import csv
import json
import shutil
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
import test_development_gold_metrics as legacy
import test_draft_gold_metrics as v2
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.evaluation.pilot_gold import (
    DevelopmentGoldCaseV3,
    gold_case_path_v3,
    gold_catalog_violations_v3,
    load_development_gold_package_v3,
    load_development_gold_v3_json,
    parse_development_gold_v3,
)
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
    ReviewInputError,
    serialize_automated_dev_scores,
)
from incident_platform.evaluation.gold import (
    DevelopmentGoldPackageError,
    DevelopmentGoldValidationError,
    load_development_gold_json,
    load_development_gold_package_v2,
    load_development_gold_v2_json,
)
from incident_platform.evaluation.metrics import PilotAttempt, ScoringInputError, score_attempt
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.development_release import select_development_release
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.variants import generate_variant

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "evaluation/dev_gold3"
CATALOG = select_development_release(load_seed_catalog(REPO / "scenarios"), release_id="dev8-r1")
PACKAGE = load_development_gold_package_v3(ROOT, CATALOG)
GOLD_BYTES = {
    key: (ROOT / gold_case_path_v3(case)).read_bytes() for key, case in PACKAGE.cases.items()
}
SCENARIO_BYTES = {
    (s.base.scenario_id, s.base.scenario_version): (REPO / "scenarios" / s.path).read_bytes()
    for s in CATALOG
}
# Deliberately malformed JSON exercises strict validation, not static type correctness.
Document = dict[str, Any]


def case(sid: str = "fire-panel-smoke-01", condition: str = "duplicate") -> DevelopmentGoldCaseV3:
    return PACKAGE.case_for(
        f"{sid}.{condition}",
        "r1" if sid not in ("fire-smoke-room-01", "equipment-ahu-fan-fault-01") else "r2",
    )


def document() -> Document:
    return case().model_dump(mode="json")


def attempt(gold: DevelopmentGoldCaseV3 | None = None, **changes: Any) -> PilotAttempt:
    gold = gold or case()
    seed = CATALOG.find(gold.scenario_id, gold.scenario_version)
    assert seed is not None
    instance = generate_variant(seed.base, gold.evidence_variant).instance
    run_id = changes.get("run_id", "run-1")
    values = {
        "run_id": run_id,
        "retry_of_run_id": None,
        "suite_id": "test-suite",
        "batch_id": "test-batch",
        "config_id": "test-config",
        "configuration": "B1",
        "config_hash": None,
        "shared_factors_fingerprint": None,
        "scenario_id": gold.scenario_id,
        "scenario_version": gold.scenario_version,
        "scenario_instance_id": gold.scenario_instance_id,
        "evidence_variant": gold.evidence_variant,
        "repetition_index": 1,
        "incident_id": f"inc-{gold.scenario_id}",
        "state_version": None,
        "delivered_evidence_ids": frozenset(e.evidence_input.evidence_id for e in instance.events),
        "failure_class": None,
        "raw_output": legacy.output_text(gold, run_id=run_id),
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
    return PilotAttempt.model_validate(values)


def review(index: int) -> Document:
    return {
        "schema_id": "development_review",
        "schema_version": "1.0.0",
        "review_id": f"test-review-{index}",
        "review_policy_version": "automated-dev-review-r1",
        "review_basis": "automated_dev",
        "split": "development",
        "reviewer_id": f"test-reviewer-{index}",
        "reviewer_kind": "automated",
        "execution_ref": f"test-execution-{index}",
        "rubric_version": DEV8_REVIEW_RUBRIC,
        "cases": [
            {
                "scenario_instance_id": g.scenario_instance_id,
                "scenario_version": g.scenario_version,
                "gold_sha256": sha256(GOLD_BYTES[k]).hexdigest(),
                "scenario_sha256": sha256(
                    SCENARIO_BYTES[(g.scenario_id, g.scenario_version)]
                ).hexdigest(),
                "verdict": "accepted",
                "checks": sorted(REQUIRED_CHECKS),
                "rationale": "Synthetic verifier test receipt; not an actual content review.",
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
        "gold_sources": GOLD_BYTES,
        "scenario_sources": SCENARIO_BYTES,
        "review_ids": ("test-review-1", "test-review-2"),
        "review_source": Source(review(1), review(2)),
        "content_author_ids": frozenset({"automated-dev8-gold-author"}),
    }
    options.update(changes)
    attempts = options.pop("attempts", [attempt()])
    return serialize_automated_dev_scores_v3(attempts, **options)


def test_homogeneous_full_matrix_and_authored_class_support() -> None:
    assert len(PACKAGE.cases) == 48
    assert Counter(g.expected_decision for g in PACKAGE.cases.values()) == {
        "recommend_action": 10,
        "human_handoff": 19,
        "request_information": 19,
    }
    assert sum(g.expects_missing_information for g in PACKAGE.cases.values()) == 37
    assert sum(bool(g.expected_conflicts) for g in PACKAGE.cases.values()) == 8
    for key, gold in PACKAGE.cases.items():
        assert gold.schema_version == "3.0.0" and gold.gold_version == "dev-gold-r3"
        assert gold.annotation_status == "draft" and gold.author_kind == "automated"
        assert (
            gold.source_scenario_sha256
            == sha256(SCENARIO_BYTES[(gold.scenario_id, gold.scenario_version)]).hexdigest()
        )
        assert not gold_catalog_violations_v3(gold, CATALOG)
        assert load_development_gold_v3_json(GOLD_BYTES[key]) == gold
        if gold.scenario_version == "r2":
            prior = v2.GOLD_ROOT / gold_case_path_v3(gold).replace("dev-gold-r3", "dev-gold-r2")
            assert gold.derived_from_gold_sha256 == sha256(prior.read_bytes()).hexdigest()
            old = load_development_gold_v2_json(prior.read_bytes())
            for field in (
                "required_evidence_ids",
                "relevant_evidence_ids",
                "expected_conflicts",
                "expects_missing_information",
                "expected_decision",
                "expected_terminal_status",
                "evidence_equivalence_groups",
            ):
                assert getattr(gold, field) == getattr(old, field)
        else:
            assert gold.derived_from_gold_sha256 is None
        assert (
            "reviewer_id" not in DevelopmentGoldCaseV3.model_fields
            and "review_status" not in DevelopmentGoldCaseV3.model_fields
        )


@pytest.mark.parametrize("gold", list(PACKAGE.cases.values()), ids=lambda g: g.scenario_instance_id)
def test_every_case_scores_hand_authored_expected_response(gold: DevelopmentGoldCaseV3) -> None:
    row = score_attempt_v3(gold, attempt(gold), catalog=CATALOG)
    assert row.decision_correctness == row.evidence_grounding_recall == 1.0
    assert (
        row.conflict_precision
        == row.conflict_recall
        == row.missing_information_detection_correct
        == 1.0
    )
    assert (
        row.metric_version == "dev-pilot-metrics-r3"
        and row.task_profile == "pilot-decision-class-r1"
    )
    assert row.annotation_status == "draft" and row.duration_ms is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "2.0.0"),
        ("schema_version", "3.1.0"),
        ("schema_version", None),
        ("schema_version", 3),
        ("schema_id", "scenario_base"),
    ],
)
def test_exact_envelope(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(EnvelopeError):
        parse_development_gold_v3(doc)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gold_version", "dev-gold-r2"),
        ("annotation_status", "approved"),
        ("task_profile", "full-sop-response"),
        ("reviewer_id", "Thien-lee-44"),
        ("review_status", "reviewed"),
        ("author_kind", "human"),
        ("source_scenario_sha256", "x"),
        ("derived_from_gold_sha256", "x"),
        ("annotation_rationale", " "),
        ("scenario_instance_id", "wrong"),
        ("expects_missing_information", 0),
        ("required_evidence_ids", ["not-relevant"]),
        ("evidence_equivalence_groups", []),
        ("expected_terminal_status", "final_recommendation"),
    ],
)
def test_semantic_metadata_rejections(field: str, value: object) -> None:
    doc = document()
    doc[field] = value
    with pytest.raises(DevelopmentGoldValidationError):
        parse_development_gold_v3(doc)


def test_duplicate_json_nonobject_and_missing_version() -> None:
    with pytest.raises(InvalidJsonError):
        load_development_gold_v3_json(
            '{"schema_id":"development_gold","schema_id":"development_gold"}'
        )
    with pytest.raises(DevelopmentGoldValidationError):
        parse_development_gold_v3([])
    doc = document()
    del doc["schema_version"]
    with pytest.raises(EnvelopeError):
        parse_development_gold_v3(doc)


def test_legacy_readers_scorer_and_review_gate_do_not_admit_v3() -> None:
    raw = next(iter(GOLD_BYTES.values()))
    for reader in (
        load_development_gold_json,
        load_development_gold_v2_json,
        load_scenario_base_json,
    ):
        with pytest.raises(EnvelopeError):
            reader(raw)
    with pytest.raises(ValidationError):
        score_attempt(case(), attempt(), catalog=CATALOG)
    with pytest.raises(EnvelopeError):
        load_development_gold_v3_json(
            next(iter(v2.GOLD_ROOT.rglob("*.dev-gold-r2.json"))).read_bytes()
        )
    with pytest.raises(DevelopmentGoldPackageError):
        load_development_gold_package_v2(ROOT, CATALOG)
    with pytest.raises(EnvelopeError):
        serialize_automated_dev_scores(
            [attempt()],
            catalog=CATALOG,
            gold_sources=GOLD_BYTES,
            scenario_sources=SCENARIO_BYTES,
            review_ids=("test-review-1", "test-review-2"),
            review_source=Source(review(1), review(2)),
            rubric_version=DEV8_REVIEW_RUBRIC,
            content_author_ids=frozenset({"author"}),
        )


@pytest.mark.parametrize(
    "kind",
    ["missing", "foreign", "bad_json", "wrong_path", "unknown_case", "bad_partition"],
)
def test_package_rejects_missing_mixed_and_malformed(tmp_path: Path, kind: str) -> None:
    dest = tmp_path / "gold"
    shutil.copytree(ROOT, dest)
    path = next(dest.rglob("*.json"))
    if kind == "missing":
        path.unlink()
    elif kind == "foreign":
        shutil.copy(next(v2.GOLD_ROOT.rglob("*.dev-gold-r2.json")), dest / "foreign.json")
    elif kind == "bad_json":
        path.write_text("{")
    elif kind == "wrong_path":
        path.rename(path.with_name("wrong.dev-gold-r3.json"))
    elif kind == "unknown_case":
        doc = json.loads(path.read_bytes())
        doc.update(scenario_id="other", scenario_instance_id=f"other.{doc['evidence_variant']}")
        path.unlink()
        target = (
            dest / "other" / doc["scenario_version"] / f"{doc['evidence_variant']}.dev-gold-r3.json"
        )
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(doc))
    elif kind == "bad_partition":
        doc = json.loads(path.read_bytes())
        doc["evidence_equivalence_groups"].append(["not-delivered"])
        path.write_text(json.dumps(doc))
    with pytest.raises(DevelopmentGoldPackageError):
        load_development_gold_package_v3(dest, CATALOG)


def test_missing_root_catalog_and_unreadable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(DevelopmentGoldPackageError):
        load_development_gold_package_v3(tmp_path / "absent", CATALOG)
    with pytest.raises(DevelopmentGoldValidationError):
        load_development_gold_package_v3(ROOT, v2.CATALOG)
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        if path.name == "clean.dev-gold-r3.json":
            raise OSError("synthetic inaccessible")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(DevelopmentGoldPackageError) as error:
        load_development_gold_package_v3(ROOT, CATALOG)
    assert any(p.code == "UNREADABLE_FILE" for p in error.value.problems)


@pytest.mark.parametrize("failure", ["timeout", "provider_error", "cancelled", "invalid_output"])
def test_failed_attempts_retained(failure: str) -> None:
    row = score_attempt_v3(case(), attempt(failure_class=failure, raw_output=None), catalog=CATALOG)
    assert row.outcome == failure and not row.scorable and row.decision_correctness is None
    assert row.validator_version is None


def test_output_validation_and_pair_rejections() -> None:
    gold = case()
    with pytest.raises(ScoringInputError, match="GOLD_CONTEXT_REQUIRED"):
        score_attempt_v3(gold, attempt())
    with pytest.raises(ScoringInputError, match="UNSUPPORTED_GOLD_METRIC_PAIR"):
        score_attempt_v3(gold, attempt(), catalog=CATALOG, metric_version="dev-pilot-metrics-r2")
    with pytest.raises(ScoringInputError, match="GOLD_ATTEMPT_MISMATCH"):
        score_attempt_v3(gold, attempt(scenario_version="other"), catalog=CATALOG)
    with pytest.raises(ScoringInputError, match="VALIDATION_DISAGREEMENT"):
        score_attempt_v3(gold, attempt(raw_output="{}"), catalog=CATALOG)
    row = score_attempt_v3(
        gold, attempt(raw_output="{}", failure_class="invalid_output"), catalog=CATALOG
    )
    assert not row.scorable and row.violation_codes and row.validator_version
    with pytest.raises(ScoringInputError, match="DRAFT_GOLD_NOT_REPORTABLE"):
        serialize_pilot_scores_v3_csv([row], include_draft_annotations=False)
    with pytest.raises(ScoringInputError, match="UNSUPPORTED_GOLD_METRIC_PAIR"):
        serialize_pilot_scores_v3_csv(
            [replace(row, metric_version="future")], include_draft_annotations=True
        )
    with pytest.raises(ScoringInputError, match="DUPLICATE_RUN_ID"):
        serialize_pilot_scores_v3_csv([row, row], include_draft_annotations=True)


def test_equivalence_and_irrelevant_precision() -> None:
    gold = case()
    pair = next(g for g in gold.evidence_equivalence_groups if len(g) == 2)
    original = next(e for e in pair if e in gold.required_evidence_ids)
    copy = next(e for e in pair if e != original)
    citations = tuple(copy if e == original else e for e in gold.required_evidence_ids)
    row = score_attempt_v3(
        gold, attempt(raw_output=legacy.output_text(gold, cite=citations)), catalog=CATALOG
    )
    assert row.evidence_grounding_recall == 1
    stale = case(condition="stale_irrelevant")
    irrelevant = next(
        e
        for g in stale.evidence_equivalence_groups
        for e in g
        if e not in stale.relevant_evidence_ids
    )
    row = score_attempt_v3(
        stale,
        attempt(
            stale,
            raw_output=legacy.output_text(stale, cite=(*stale.required_evidence_ids, irrelevant)),
        ),
        catalog=CATALOG,
    )
    assert row.evidence_grounding_precision == pytest.approx(3 / 4)


def test_report_requires_installed_quorum_and_preserves_draft() -> None:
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
    assert all(r["review_rubric_version"] == DEV8_REVIEW_RUBRIC for r in rows)
    assert "gold_review_status" not in rows[0]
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
def test_review_provenance_failures(kind: str) -> None:
    a, b = review(1), review(2)
    if kind == "author":
        a["reviewer_id"] = "automated-dev8-gold-author"
    elif kind == "same_reviewer":
        b["reviewer_id"] = a["reviewer_id"]
    elif kind == "same_execution":
        b["execution_ref"] = a["execution_ref"]
    elif kind == "rubric":
        a["rubric_version"] = "old-rubric"
    elif kind == "digest":
        a["cases"][0]["gold_sha256"] = "0" * 64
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
        "missing_gold",
        "missing_source",
        "source_changed",
        "gold_key",
        "gold_source",
        "gold_digest",
        "mutable_bytes",
    ],
)
def test_exact_source_admission(kind: str) -> None:
    gold = dict(GOLD_BYTES)
    source = dict(SCENARIO_BYTES)
    key = next(iter(gold))
    skey = next(iter(source))
    if kind == "missing_gold":
        gold.pop(key)
    elif kind == "missing_source":
        source.pop(skey)
    elif kind == "source_changed":
        doc = json.loads(source[skey])
        doc["events"][1]["evidence_input"]["payload"]["extra"] = "changed"
        source[skey] = json.dumps(doc).encode()
    elif kind == "gold_key":
        other = next(k for k in gold if k != key)
        gold[key] = gold[other]
    elif kind == "gold_source":
        doc = json.loads(gold[key])
        doc["evidence_equivalence_groups"].append(["foreign"])
        gold[key] = json.dumps(doc).encode()
    elif kind == "gold_digest":
        doc = json.loads(gold[key])
        doc["source_scenario_sha256"] = "0" * 64
        gold[key] = json.dumps(doc).encode()
    else:
        gold[key] = bytearray(gold[key])
    with pytest.raises((ReviewInputError, TypeError)):
        export(gold_sources=gold, scenario_sources=source)


def test_mutation_during_installed_callback_cannot_shrink_quorum_or_rebind_sources() -> None:
    ids = ["test-review-1", "test-review-2"]
    gold = dict(GOLD_BYTES)
    source = dict(SCENARIO_BYTES)

    class MutatingSource(Source):
        def read_review(self, review_id: str) -> bytes | None:
            ids.clear()
            gold.clear()
            source.clear()
            return super().read_review(review_id)

    rows = list(
        csv.DictReader(
            StringIO(
                export(
                    review_ids=ids,
                    gold_sources=gold,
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
def test_strict_selector_inputs(changes: Document) -> None:
    with pytest.raises((TypeError, ValidationError, ReviewInputError)):
        export(**changes)


def test_gold3_never_enters_runtime_imports_or_input_sources() -> None:
    for path in (REPO / "apps/api/src/incident_platform").rglob("*.py"):
        if "evaluation" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("incident_platform.evaluation")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "dev_gold3" not in node.value
    for raw in SCENARIO_BYTES.values():
        assert (
            b"gold_version" not in raw
            and b"expected_decision" not in raw
            and b"annotation_rationale" not in raw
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
def test_gold_invariants_cannot_be_forged(kind: str) -> None:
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
        doc.update(expected_decision="recommend_action", expected_terminal_status="final_recommendation")
    else:
        doc.update(
            expected_decision="request_information",
            expected_terminal_status="information_required",
            expects_missing_information=False,
        )
    with pytest.raises(DevelopmentGoldValidationError):
        parse_development_gold_v3(doc)


def test_source_inconsistent_gold_and_citation_fail_closed() -> None:
    gold = case()
    wrong = gold.model_copy(update={"scenario_version": "unknown"})
    assert gold_catalog_violations_v3(wrong, CATALOG)
    wrong = gold.model_copy(update={"scenario_instance_id": "other"})
    assert gold_catalog_violations_v3(wrong, CATALOG)
    doc = document()
    doc["required_evidence_ids"].append("foreign")
    doc["relevant_evidence_ids"].append("foreign")
    doc["evidence_equivalence_groups"].append(["foreign"])
    wrong = parse_development_gold_v3(doc)
    assert any(
        v.code == "GOLD_EVIDENCE_NOT_DELIVERED" for v in gold_catalog_violations_v3(wrong, CATALOG)
    )
    with pytest.raises(DevelopmentGoldValidationError):
        score_attempt_v3(wrong, attempt(), catalog=CATALOG)
    delivered = attempt().delivered_evidence_ids | {"foreign"}
    with pytest.raises(ScoringInputError, match="GOLD_EQUIVALENCE_CITATION_UNKNOWN"):
        score_attempt_v3(
            gold,
            attempt(
                delivered_evidence_ids=delivered,
                raw_output=legacy.output_text(gold, cite=("foreign",)),
            ),
            catalog=CATALOG,
        )
    with pytest.raises(ReviewInputError, match="REVIEW_ATTEMPT_CASE"):
        export(attempts=[attempt(scenario_version="unknown")])


def test_retained_replay_packet_is_exact_original_engineering_evidence() -> None:
    from zipfile import ZipFile

    from incident_platform.evidence.loader import load_evidence_json

    path = REPO / "evaluation/dev_replays/dev8-045db724.zip"
    assert (
        sha256(path.read_bytes()).hexdigest()
        == "551bd6a5dd0021e1d19ac23d644c22bc3bd369e2bac009b9f391eb419e2ca987"
    )
    lines = path.with_suffix(".sha256").read_text().splitlines()
    index = dict(line.split("  ", 1)[::-1] for line in lines if not line.startswith("#"))
    with ZipFile(path) as packet:
        assert len(packet.namelist()) == 217 and set(packet.namelist()) == set(index)
        for name, digest in index.items():
            assert sha256(packet.read(name)).hexdigest() == digest
        summary = json.loads(packet.read("inspection-summary.json"))
        assert summary["implementation_revision"] == "045db724a922c6d60b29c3a4ab514ec269277505"
        assert len(summary["runs"]) == 36 and sum(r["accepted"] for r in summary["runs"]) == 174
        ids = set()
        for item in summary["runs"]:
            name = f"{item['scenario_id']}/{item['condition']}.run.json"
            raw = packet.read(name)
            record = json.loads(raw)
            assert sha256(raw).hexdigest() == item["record_sha256"]
            assert record["execution_status"] == "completed" and record["run_id"].startswith(
                "dev8-r2-"
            )
            assert all(o["result"]["status"] == "accepted" for o in record["outcomes"])
            assert record["run_id"] not in ids
            ids.add(record["run_id"])
            evidence_paths = [
                n
                for n in packet.namelist()
                if n.startswith(f"{item['scenario_id']}/{item['condition']}.evidence/")
            ]
            assert len(evidence_paths) == item["accepted"]
            assert all(
                load_evidence_json(packet.read(n)).schema_version == "2.0.0" for n in evidence_paths
            )
            assert (
                packet.read(f"{item['scenario_id']}/source.json")
                == SCENARIO_BYTES[(item["scenario_id"], "r1")]
            )
