"""ADR 0011 source-bound v2 grounding with immutable legacy gold/CSV proofs."""

import json
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import test_development_gold_metrics as legacy
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.evaluation import (
    PILOT_METRIC_VERSION,
    PILOT_METRIC_VERSION_V2,
    DevelopmentGoldCase,
    DevelopmentGoldCaseV2,
    DevelopmentGoldPackageError,
    DevelopmentGoldValidationError,
    ScoringInputError,
    load_development_gold_json,
    load_development_gold_package,
    load_development_gold_package_v2,
    load_development_gold_v2_json,
    parse_development_gold_v2,
    score_attempt,
    serialize_handoff_csv,
    serialize_pilot_scores_csv,
    serialize_stability_csv,
    summarize_handoff,
    summarize_stability,
)
from incident_platform.scenario.catalog import (
    ReleaseSelectionError,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

REPO = Path(__file__).resolve().parents[3]
GOLD_ROOT = REPO / "evaluation/dev_gold"
CATALOG = select_catalog_release(
    load_seed_catalog(REPO / "scenarios"),
    (
        ("fire-smoke-room-01", "r2"),
        ("equipment-ahu-fan-fault-01", "r2"),
    ),
)
PACKAGE = load_development_gold_package_v2(GOLD_ROOT, CATALOG)
INSTANCES = {
    variant.instance.scenario_instance_id: variant.instance
    for seed in CATALOG
    for condition in EVIDENCE_VARIANTS
    for variant in (generate_variant(seed.base, condition),)
}
# Deliberately malformed JSON fields exercise the strict reader rather than typing.
Document = dict[str, Any]


def case(instance: str = "fire-smoke-room-01.duplicate") -> DevelopmentGoldCaseV2:
    return PACKAGE.case_for(instance, "r2")


def document(instance: str = "fire-smoke-room-01.duplicate") -> Document:
    return case(instance).model_dump(mode="json")


def attempt_for(
    gold: DevelopmentGoldCaseV2,
    *,
    cite: tuple[str, ...] | None = None,
    failure_class: str | None = None,
    raw: str | None = None,
    **changes: object,
) -> legacy.PilotAttempt:
    values: dict[str, object] = {
        "scenario_version": "r2",
        "delivered_evidence_ids": frozenset(
            e.evidence_input.evidence_id for e in INSTANCES[gold.scenario_instance_id].events
        ),
    }
    values.update(changes)
    return legacy.attempt(
        gold.scenario_instance_id,
        raw_output=(
            raw
            if raw is not None or failure_class
            else legacy.output_text(gold, cite=cite, run_id=str(changes.get("run_id", "run-1")))
        ),
        failure_class=failure_class,
        **values,
    )


def test_each_selected_r2_case_is_draft_and_source_bound() -> None:
    assert len(PACKAGE.cases) == 12
    for (instance_id, revision), gold in PACKAGE.cases.items():
        assert revision == "r2" and gold.schema_version == "2.0.0"
        assert gold.gold_version == "dev-gold-r2" and gold.review_status == "draft"
        assert (gold.author_id, gold.reviewer_id) == ("lehoangluan1", "Thien-lee-44")
        assert load_development_gold_v2_json(json.dumps(gold.model_dump(mode="json"))) == gold
        delivered = {e.evidence_input.evidence_id for e in INSTANCES[instance_id].events}
        assert set().union(*gold.evidence_equivalence_groups) == delivered
        pairs = [group for group in gold.evidence_equivalence_groups if len(group) == 2]
        assert len(pairs) == (gold.evidence_variant == "duplicate")


@pytest.mark.parametrize("instance", sorted(INSTANCES))
def test_other_quality_metrics_match_the_legacy_meaning(instance: str) -> None:
    gold = case(instance)
    old = score_attempt(legacy.gold_case(instance), legacy.attempt(instance))
    new = score_attempt(gold, attempt_for(gold), catalog=CATALOG)
    for field in (
        "decision_correctness",
        "conflict_precision",
        "conflict_recall",
        "missing_information_detected",
        "missing_information_detection_correct",
        "outcome",
        "scorable",
        "recommended_decision",
        "terminal_status",
    ):
        assert getattr(new, field) == getattr(old, field)
    assert new.metric_version == PILOT_METRIC_VERSION_V2
    assert old.metric_version == PILOT_METRIC_VERSION


@pytest.mark.parametrize(
    "instance", ["fire-smoke-room-01.duplicate", "equipment-ahu-fan-fault-01.duplicate"]
)
@pytest.mark.parametrize("citation_kind", ["original", "copy", "both"])
def test_original_copy_or_both_are_one_grounding_unit(instance: str, citation_kind: str) -> None:
    gold = case(instance)
    original, duplicate = next(
        group for group in gold.evidence_equivalence_groups if len(group) == 2
    )
    others = tuple(e for e in gold.required_evidence_ids if e != original)
    chosen = {"original": (original,), "copy": (duplicate,), "both": (original, duplicate)}
    attempt = attempt_for(gold, cite=others + chosen[citation_kind])
    raw_before = attempt.raw_output
    row = score_attempt(gold, attempt, catalog=CATALOG)
    assert row.evidence_grounding_precision == row.evidence_grounding_recall == 1.0
    assert attempt.raw_output == raw_before
    assert duplicate in row.delivered_evidence_ids


def test_global_citation_union_crosses_claim_and_action_without_double_credit() -> None:
    gold = case()
    original, duplicate = next(
        group for group in gold.evidence_equivalence_groups if len(group) == 2
    )
    output = json.loads(legacy.output_text(gold))
    output["proposed_actions"][0]["evidence_refs"] = [{"evidence_id": duplicate}]
    assert original in json.dumps(output)
    row = score_attempt(gold, attempt_for(gold, raw=json.dumps(output)), catalog=CATALOG)
    assert row.evidence_grounding_precision == row.evidence_grounding_recall == 1.0


def test_irrelevant_singleton_and_empty_conventions_are_preserved() -> None:
    gold = case("fire-smoke-room-01.stale_irrelevant")
    irrelevant = next(
        e
        for group in gold.evidence_equivalence_groups
        for e in group
        if e not in gold.relevant_evidence_ids
    )
    row = score_attempt(
        gold, attempt_for(gold, cite=gold.required_evidence_ids + (irrelevant,)), catalog=CATALOG
    )
    assert row.evidence_grounding_precision == pytest.approx(4 / 5)
    assert row.evidence_grounding_recall == 1.0
    empty_citations = score_attempt(gold, attempt_for(gold, cite=()), catalog=CATALOG)
    assert empty_citations.evidence_grounding_precision == 0.0
    assert empty_citations.evidence_grounding_recall == 0.0
    empty_expected = gold.model_copy(
        update={"required_evidence_ids": (), "relevant_evidence_ids": ()}
    )
    empty = score_attempt(empty_expected, attempt_for(gold, cite=()), catalog=CATALOG)
    assert empty.evidence_grounding_precision == empty.evidence_grounding_recall == 1.0


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.pop("evidence_equivalence_groups"),
        lambda d: d.update(evidence_equivalence_groups=[]),
        lambda d: d["evidence_equivalence_groups"].append([]),
        lambda d: d["evidence_equivalence_groups"][0].append(
            d["evidence_equivalence_groups"][0][0]
        ),
        lambda d: d["evidence_equivalence_groups"].append([d["evidence_equivalence_groups"][0][0]]),
        lambda d: d["evidence_equivalence_groups"].pop(),
        lambda d: d.update(reviewer_id=d["author_id"]),
    ],
)
def test_malformed_or_self_reviewed_v2_gold_is_rejected(change: Any) -> None:
    value = document()
    change(value)
    with pytest.raises(DevelopmentGoldValidationError):
        parse_development_gold_v2(value)


@pytest.mark.parametrize("version", ["1.0.0", "2.1.0", "3.0.0"])
def test_v2_reader_accepts_only_its_exact_schema(version: str) -> None:
    value = document()
    value["schema_version"] = version
    with pytest.raises(EnvelopeError):
        parse_development_gold_v2(value)
    with pytest.raises(EnvelopeError):
        load_development_gold_json(json.dumps(document()))
    with pytest.raises(ValidationError):
        DevelopmentGoldCase.model_validate(document())


def test_source_context_rejects_foreign_or_wrong_authored_groups() -> None:
    gold = case("fire-smoke-room-01.stale_irrelevant")
    groups = [list(group) for group in gold.evidence_equivalence_groups]
    irrelevant_index = next(
        i for i, group in enumerate(groups) if group[0] not in gold.relevant_evidence_ids
    )
    groups[irrelevant_index] = ["ev-foreign"]
    forged = gold.model_copy(update={"evidence_equivalence_groups": tuple(map(tuple, groups))})
    with pytest.raises(DevelopmentGoldValidationError) as caught:
        score_attempt(forged, attempt_for(gold), catalog=CATALOG)
    assert {v.code for v in caught.value.violations} == {"GOLD_EQUIVALENCE_PARTITION_MISMATCH"}
    duplicate = case()
    groups = [list(group) for group in duplicate.evidence_equivalence_groups]
    groups[0][1], groups[1][0] = groups[1][0], groups[0][1]
    forged_pair = duplicate.model_copy(
        update={"evidence_equivalence_groups": tuple(map(tuple, groups))}
    )
    with pytest.raises(DevelopmentGoldValidationError) as caught:
        score_attempt(forged_pair, attempt_for(duplicate), catalog=CATALOG)
    assert {v.code for v in caught.value.violations} == {"GOLD_EQUIVALENCE_PARTITION_MISMATCH"}
    with pytest.raises(ScoringInputError, match="GOLD_CONTEXT_REQUIRED"):
        score_attempt(duplicate, attempt_for(duplicate))


def test_group_order_is_not_score_meaning_and_unsupported_metric_pairs_fail() -> None:
    gold = case()
    reordered = gold.model_copy(
        update={
            "evidence_equivalence_groups": tuple(
                tuple(reversed(group)) for group in reversed(gold.evidence_equivalence_groups)
            ),
        }
    )
    assert score_attempt(reordered, attempt_for(gold), catalog=CATALOG) == score_attempt(
        gold,
        attempt_for(gold),
        catalog=CATALOG,
    )
    with pytest.raises(ScoringInputError, match="UNSUPPORTED_GOLD_METRIC_PAIR"):
        score_attempt(gold, attempt_for(gold), catalog=CATALOG, metric_version=PILOT_METRIC_VERSION)
    with pytest.raises(ScoringInputError, match="UNSUPPORTED_GOLD_METRIC_PAIR"):
        score_attempt(
            legacy.gold_case(legacy.FIRE_CLEAN),
            legacy.attempt(),
            metric_version=PILOT_METRIC_VERSION_V2,
        )


@pytest.mark.parametrize(
    "failure,raw",
    [
        ("timeout", None),
        ("provider_error", None),
        ("cancelled", None),
        ("scenario_failed", None),
        ("invalid_output", "{"),
        ("invalid_output", None),
    ],
)
def test_every_failed_or_invalid_attempt_keeps_its_r2_row(failure: str, raw: str | None) -> None:
    gold = case()
    row = score_attempt(gold, attempt_for(gold, failure_class=failure, raw=raw), catalog=CATALOG)
    assert row.outcome == failure and not row.scorable
    assert row.evidence_grounding_precision is row.evidence_grounding_recall is None
    assert row.metric_version == PILOT_METRIC_VERSION_V2 and row.gold_review_status == "draft"


def test_unknown_citations_cannot_gain_equivalence_credit() -> None:
    gold = case()
    invalid = score_attempt(
        gold,
        attempt_for(gold, cite=("ev-unknown",), failure_class="invalid_output"),
        catalog=CATALOG,
    )
    assert invalid.outcome == "invalid_output" and invalid.evidence_grounding_precision is None
    forged = attempt_for(
        gold, cite=("ev-unknown",), delivered_evidence_ids=frozenset({"ev-unknown"})
    )
    with pytest.raises(ScoringInputError, match="GOLD_EQUIVALENCE_CITATION_UNKNOWN"):
        score_attempt(gold, forged, catalog=CATALOG)


def test_draft_reports_stay_blocked_and_mixed_versions_never_aggregate() -> None:
    gold = case()
    row = score_attempt(gold, attempt_for(gold), catalog=CATALOG)
    for writer, values in (
        (serialize_pilot_scores_csv, [row]),
        (serialize_stability_csv, summarize_stability([row], expected_repetitions=1)),
        (serialize_handoff_csv, summarize_handoff([row])),
    ):
        with pytest.raises(ScoringInputError, match="DRAFT_GOLD_NOT_REPORTABLE"):
            writer(values, include_draft_gold=False)
        assert "dev-gold-r2" in writer(values, include_draft_gold=True)
    with pytest.raises(ScoringInputError, match="MIXED_GROUP"):
        summarize_handoff([row, replace(row, run_id="other", metric_version=PILOT_METRIC_VERSION)])


@pytest.mark.parametrize("selected_v2", [False, True])
@pytest.mark.parametrize("mutation", ["json", "schema", "path", "unknown_file"])
def test_retained_foreign_revisions_are_strictly_validated(
    tmp_path: Path,
    selected_v2: bool,
    mutation: str,
) -> None:
    target = tmp_path / "gold"
    shutil.copytree(GOLD_ROOT, target)
    foreign = target / "fire-smoke-room-01" / ("r1" if selected_v2 else "r2")
    source = next(foreign.glob("clean.*.json"))
    if mutation == "json":
        source.write_text("{", "utf-8")
    elif mutation == "schema":
        value = json.loads(source.read_text("utf-8"))
        value["schema_version"] = "9.0.0"
        source.write_text(json.dumps(value), "utf-8")
    elif mutation == "path":
        source.rename(source.with_name(source.name.replace("clean.", "renamed.")))
    else:
        (target / "foreign.dev-gold-r9.json").write_text("{}", "utf-8")
    with pytest.raises(DevelopmentGoldPackageError) as caught:
        if selected_v2:
            load_development_gold_package_v2(target, CATALOG)
        else:
            load_development_gold_package(target, legacy.CATALOG, gold_version=legacy.GOLD_VERSION)
    assert {p.code for p in caught.value.problems} & {
        "INVALID_ARTIFACT",
        "PATH_IDENTITY_MISMATCH",
        "UNEXPECTED_FILE",
    }


def test_selected_completeness_does_not_count_retained_revisions() -> None:
    assert len(legacy.PACKAGE.cases) == len(PACKAGE.cases) == 12
    with pytest.raises(ReleaseSelectionError):
        load_development_gold_package_v2(GOLD_ROOT, load_seed_catalog(REPO / "scenarios"))


def test_legacy_csv_bytes_and_formulas_match_the_prechange_golden_vectors() -> None:
    rows = legacy._rows()
    text = {
        "scores": serialize_pilot_scores_csv(rows, include_draft_gold=True),
        "stability": serialize_stability_csv(
            summarize_stability(rows, expected_repetitions=3), include_draft_gold=True
        ),
        "handoff": serialize_handoff_csv(summarize_handoff(rows), include_draft_gold=True),
    }
    assert {name: sha256(value.encode("utf-8")).hexdigest() for name, value in text.items()} == {
        "scores": "b086281c97ab4b1944f85980196f3aaac9d71b924d812d183e554600baaec9e1",
        "stability": "8bebcb28d3aad8edded9ba095826ace4b2c4efc520295b8a11baddec34f76846",
        "handoff": "a49f296228eecb0572d2592dbe7cd9746a39c70afcde6a077fed678a3d602619",
    }


def test_legacy_gold_bytes_match_the_prechange_artifacts() -> None:
    # Pinned from LF Git blobs at 9150e363 and their full CRLF checkout forms.
    # This tests checkout representations; archived runtime bytes/hashes stay exact.
    expected = {
        "equipment-ahu-fan-fault-01/r1/clean.dev-gold-r1.json": (
            "380a5dfd61462078da90304257a41698cb225098af3a0788819d81808e9ab1e8",
            "c26011aa849e5aa74f4d65afb648c4cd616d1aa8e0f9f258c56360476a8e785a",
        ),
        "equipment-ahu-fan-fault-01/r1/conflicting.dev-gold-r1.json": (
            "f54bda9b9f09643f5f258110565baec9cabc32a0a1ddb7e959a8c5ebdd94372c",
            "077c26d43d85dcaaf65af07b8b3e6ac600df0fee1a70a31779f5aa433d124cc8",
        ),
        "equipment-ahu-fan-fault-01/r1/delayed.dev-gold-r1.json": (
            "138542264a54cbf85298da6f7b0f2b0f6b7c92950f5c2e0e935fc90743f7176e",
            "6a7b30367803133030cf769140d5352c8d7f756bb329abd0b88c19b3a95f923a",
        ),
        "equipment-ahu-fan-fault-01/r1/duplicate.dev-gold-r1.json": (
            "d5c85805c8a55364363c49b87e7d63105c0856410fd6cb06466f712961bcca2e",
            "b133464edc6e4496761ffdf19bf3d5fbc014777b7744b5d99aeadc0bbfef148b",
        ),
        "equipment-ahu-fan-fault-01/r1/missing.dev-gold-r1.json": (
            "c55956bc3718aa2c7d465a79e55f5f8f27d6f148e30390d3cb72159482f41ff8",
            "87cf815b38e3c93bb2ae8ecabc5836a5bf7b7889607876861aca71867be2112a",
        ),
        "equipment-ahu-fan-fault-01/r1/stale_irrelevant.dev-gold-r1.json": (
            "e11b7cfe8574324e1901d86edb0c59879e9694a3bb5a68f5a6b301773d0083b2",
            "b803c11bd49ae9b7f2790341d88567e77b8dcd1023c7cbb7476998d663e5bcbb",
        ),
        "fire-smoke-room-01/r1/clean.dev-gold-r1.json": (
            "ad5b8c7d72c18e1ecebb4d5c9ee9bbbbf7b6749669c8b38c4aa6d8e31c94d4f3",
            "72387b1458bcf491bcc6156f83a8f0f0f9cd1f3acc0b4712be814a1b3ff3b86d",
        ),
        "fire-smoke-room-01/r1/conflicting.dev-gold-r1.json": (
            "8a2c152f04f3dcb44887d95b6ea923b1139acbcbe67a7bd8091262e80341fdae",
            "cf89b6a0b5b3e44032e19acf035f62d742c92830fe7f896f06d0852ad5c6a43b",
        ),
        "fire-smoke-room-01/r1/delayed.dev-gold-r1.json": (
            "da8dab971725b5d9cf65ee6f6bfd72a0471ef8f9f137b115790f7dcb753e60ff",
            "560776167ee22f3cef97d3f7e2546de0711769457e5e41c26a04df7d37a21630",
        ),
        "fire-smoke-room-01/r1/duplicate.dev-gold-r1.json": (
            "dae1cb57650e9b48b5ded6dc2daba3dd7c72ffe7eb36e4e8126777a8da382d7c",
            "49e9a5b5eb7bef2c9859a1794645da6126e7430788b3d06e98e9b27f316ce387",
        ),
        "fire-smoke-room-01/r1/missing.dev-gold-r1.json": (
            "e8975ed3aeed9e8d15965078dc86238ffa25b690a27c83e23661d28bac29a633",
            "32f4f15f52eb2caa097ef952641230d58b5571765dc8c8508ddd1b55edfcf0a9",
        ),
        "fire-smoke-room-01/r1/stale_irrelevant.dev-gold-r1.json": (
            "0f11994da1d0698ec75ecb5c8c0a4c3ec61c4cb6fbf953e52e43a32a7bc1da70",
            "45729427ae14805e7d7ee6b0b2d5ae761c23d6ff6a38d40116349217ba421023",
        ),
    }
    actual = {
        path.relative_to(GOLD_ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in GOLD_ROOT.rglob("*.dev-gold-r1.json")
    }
    assert actual.keys() == expected.keys()
    for relative, digest in actual.items():
        assert digest in expected[relative], relative
