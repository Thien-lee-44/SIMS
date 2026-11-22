"""EVAL-03/05 pilot slice (#77): DEV gold, no-leak boundary, scoring and CSV export."""

import ast
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.evaluation import (
    PILOT_METRIC_VERSION,
    DevelopmentGoldCase,
    DevelopmentGoldPackage,
    DevelopmentGoldPackageError,
    DevelopmentGoldValidationError,
    PilotAttempt,
    PilotMetricRow,
    ScoringInputError,
    gold_instance_violations,
    load_development_gold_json,
    load_development_gold_package,
    parse_development_gold,
    score_attempt,
    serialize_handoff_csv,
    serialize_pilot_scores_csv,
    serialize_stability_csv,
    summarize_handoff,
    summarize_stability,
)
from incident_platform.output import (
    DECISION_TERMINAL_STATUS,
    STRUCTURED_OUTPUT_VALIDATOR_VERSION,
    RecommendedDecision,
)
from incident_platform.scenario.catalog import load_seed_catalog, select_catalog_release
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    parse_scenario,
)
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

REPO = Path(__file__).resolve().parents[3]
GOLD_ROOT = REPO / "evaluation" / "dev_gold"
SOURCE_ROOT = REPO / "apps" / "api" / "src" / "incident_platform"
GOLD_VERSION = "dev-gold-r1"
CATALOG = select_catalog_release(load_seed_catalog(REPO / "scenarios"), (
    ("fire-smoke-room-01", "r1"), ("equipment-ahu-fan-fault-01", "r1"),
))
PACKAGE = load_development_gold_package(GOLD_ROOT, CATALOG, gold_version=GOLD_VERSION)
INSTANCES: dict[str, ScenarioDefinition] = {
    variant.instance.scenario_instance_id: variant.instance
    for seed in CATALOG.seeds
    for variant in (generate_variant(seed.base, c) for c in EVIDENCE_VARIANTS)
}
FIRE_CLEAN = "fire-smoke-room-01.clean"
FIRE_CONFLICTING = "fire-smoke-room-01.conflicting"
EQUIPMENT_CONFLICTING = "equipment-ahu-fan-fault-01.conflicting"


def gold_case(instance: str, version: str = "r1") -> DevelopmentGoldCase:
    return PACKAGE.case_for(instance, version)


def gold_path(instance: str, version: str = "r1") -> str:
    """The case's path in the version-aware package layout."""
    scenario_id, variant = instance.rsplit(".", 1)
    return f"{scenario_id}/{version}/{variant}.{GOLD_VERSION}.json"


def gold_document(instance: str) -> dict[str, object]:
    loaded: dict[str, object] = json.loads((GOLD_ROOT / gold_path(instance)).read_text("utf-8"))
    return loaded


def delivered(instance: str) -> frozenset[str]:
    return frozenset(event.evidence_input.evidence_id for event in INSTANCES[instance].events)


def output_text(
    gold: DevelopmentGoldCase,
    *,
    run_id: str = "run-1",
    decision: RecommendedDecision | None = None,
    cite: tuple[str, ...] | None = None,
    conflicts: list[dict[str, object]] | None = None,
    missing: bool | None = None,
) -> str:
    """A structured_output@1.0.0 document; by default the answer gold expects."""
    chosen = decision or gold.expected_decision
    cited = cite if cite is not None else gold.required_evidence_ids
    if conflicts is None:
        conflicts = [
            {
                "conflict_id": f"model-conflict-{index}",
                "propositions": ["One reading.", "Another reading."],
                "evidence_refs": [
                    {"evidence_id": e} for e in (*item.evidence_ids_a, *item.evidence_ids_b)
                ],
            }
            for index, item in enumerate(gold.expected_conflicts)
        ]
    wants_missing = gold.expects_missing_information if missing is None else missing
    document = {
        "schema_id": "structured_output",
        "schema_version": "1.0.0",
        "run_id": run_id,
        "incident_id": f"inc-{gold.scenario_id}",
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
        "terminal": {
            "status": DECISION_TERMINAL_STATUS[chosen],
            "reason": "Reason.",
            "operator_decision_requested": "Decide?" if chosen == "human_handoff" else None,
        },
    }
    return json.dumps(document)


def attempt(
    instance: str = FIRE_CLEAN,
    *,
    raw_output: str | None = None,
    failure_class: str | None = None,
    **overrides: object,
) -> PilotAttempt:
    gold = gold_case(instance)
    values: dict[str, object] = {
        "run_id": "run-1",
        "retry_of_run_id": None,
        "suite_id": "b1-dev-pilot",
        "batch_id": "smoke-1",
        "config_id": "config-1",
        "configuration": "B1",
        "config_hash": None,
        "shared_factors_fingerprint": None,
        "scenario_id": gold.scenario_id,
        "scenario_version": gold.scenario_version,
        "scenario_instance_id": instance,
        "evidence_variant": gold.evidence_variant,
        "repetition_index": 1,
        "incident_id": f"inc-{gold.scenario_id}",
        "state_version": None,
        "delivered_evidence_ids": delivered(instance),
        "failure_class": failure_class,
        "raw_output": raw_output if raw_output is not None or failure_class else output_text(gold),
        "max_raw_output_chars": 200_000,
        "duration_ms": 1200,
        "provider_latency_ms": None,
        "input_tokens": None,
        "output_tokens": 310,
        "agent_calls": 1,
        "llm_calls": 1,
        "tool_calls": 0,
        "retrieval_calls": None,
    }
    values.update(overrides)
    return PilotAttempt.model_validate(values)


# --- the committed gold package ---------------------------------------------------


def test_every_dev_instance_has_exactly_one_draft_gold_case() -> None:
    assert sorted(PACKAGE.cases) == sorted((instance, "r1") for instance in INSTANCES)
    assert len(PACKAGE.cases) == 12
    for case in PACKAGE.cases.values():
        assert case.split == "development"
        assert case.review_status == "draft"
        assert case.gold_version == GOLD_VERSION
        assert (case.author_id, case.reviewer_id) == ("lehoangluan1", "Thien-lee-44")


@pytest.mark.parametrize(
    ("instance", "decision", "conflict_sides", "expects_missing"),
    [
        ("fire-smoke-room-01.missing", "recommend_action", None, False),
        (
            FIRE_CONFLICTING,
            "human_handoff",
            (
                ("ev-report-guard-02-clear",),
                ("ev-sd-201-alarm", "ev-hd-201-high", "ev-cam-2f-03-smoke", "ev-report-guard-01"),
            ),
            False,
        ),
        ("equipment-ahu-fan-fault-01.missing", "recommend_action", None, False),
        (
            EQUIPMENT_CONFLICTING,
            "request_information",
            (("ev-ahu-3-airflow-normal",), ("ev-ahu-3-fan-fault", "ev-report-tech-01")),
            True,
        ),
    ],
)
def test_owner_decisions_for_degraded_instances(
    instance: str,
    decision: str,
    conflict_sides: tuple[tuple[str, ...], tuple[str, ...]] | None,
    expects_missing: bool,
) -> None:
    case = gold_case(instance)

    assert case.expected_decision == decision
    assert case.expects_missing_information is expects_missing
    sides = [(c.evidence_ids_a, c.evidence_ids_b) for c in case.expected_conflicts]
    assert sides == ([conflict_sides] if conflict_sides else [])


@pytest.mark.parametrize("variant", ["stale_irrelevant"])
@pytest.mark.parametrize("scenario_id", ["fire-smoke-room-01", "equipment-ahu-fan-fault-01"])
def test_injected_stale_and_irrelevant_evidence_is_not_relevant(
    scenario_id: str, variant: str
) -> None:
    instance = f"{scenario_id}.{variant}"
    clean = gold_case(f"{scenario_id}.clean")
    case = gold_case(instance)

    assert case.relevant_evidence_ids == clean.relevant_evidence_ids
    assert set(case.relevant_evidence_ids) < delivered(instance)


def test_gold_cites_only_evidence_the_instance_delivers() -> None:
    for (instance, _version), item in PACKAGE.cases.items():
        assert gold_instance_violations(item, INSTANCES[instance]) == []
    document = gold_document("fire-smoke-room-01.missing")
    document["required_evidence_ids"] = ["ev-hd-201-high"]
    document["relevant_evidence_ids"] = ["ev-hd-201-high"]
    omitted = parse_development_gold(document)

    violations = gold_instance_violations(omitted, INSTANCES["fire-smoke-room-01.missing"])

    assert [(v.code, v.loc) for v in violations] == [
        ("GOLD_EVIDENCE_NOT_DELIVERED", ("required_evidence_ids", 0)),
        ("GOLD_EVIDENCE_NOT_DELIVERED", ("relevant_evidence_ids", 0)),
    ]
    other = gold_instance_violations(gold_case(FIRE_CLEAN), INSTANCES[FIRE_CONFLICTING])
    assert ("GOLD_INSTANCE_MISMATCH", ("scenario_instance_id",)) in [
        (v.code, v.loc) for v in other
    ]


CONFLICT = ("expected_conflicts", 0)
INVALID_GOLD_CASES: list[tuple[str, str, tuple[str | int, ...], object, str]] = [
    ("instance-id", FIRE_CLEAN, ("scenario_instance_id",), "fire-smoke-room-01.missing",
     "GOLD_INSTANCE_ID_MISMATCH"),
    ("self-review", FIRE_CLEAN, ("reviewer_id",), "lehoangluan1", "GOLD_SELF_REVIEW"),
    ("required-not-relevant", FIRE_CLEAN, ("relevant_evidence_ids",), ["ev-sd-201-alarm"],
     "REQUIRED_EVIDENCE_NOT_RELEVANT"),
    ("conflict-not-relevant", FIRE_CONFLICTING, ("relevant_evidence_ids",),
     ["ev-sd-201-alarm", "ev-hd-201-high", "ev-cam-2f-03-smoke", "ev-report-guard-01"],
     "CONFLICT_EVIDENCE_NOT_RELEVANT"),
    ("conflict-sides-overlap", FIRE_CONFLICTING, (*CONFLICT, "evidence_ids_b"),
     ["ev-report-guard-02-clear"], "CONFLICT_SIDES_OVERLAP"),
    ("conflict-side-empty", FIRE_CONFLICTING, (*CONFLICT, "evidence_ids_a"), [], "too_short"),
    ("conflict-side-duplicate", FIRE_CONFLICTING, (*CONFLICT, "evidence_ids_b"),
     ["ev-sd-201-alarm", "ev-sd-201-alarm"], "DUPLICATE_SET_ELEMENT"),
    ("decision-terminal", FIRE_CLEAN, ("expected_terminal_status",), "human_handoff",
     "GOLD_DECISION_TERMINAL_MISMATCH"),
    ("final-with-missing", FIRE_CLEAN, ("expects_missing_information",), True,
     "GOLD_FINAL_WITH_UNRESOLVED_ITEMS"),
    ("request-without-missing", EQUIPMENT_CONFLICTING, ("expects_missing_information",), False,
     "GOLD_REQUEST_WITHOUT_MISSING_INFORMATION"),
    ("evaluation-split", FIRE_CLEAN, ("split",), "evaluation", "literal_error"),
    ("unknown-decision", FIRE_CLEAN, ("expected_decision",), "evacuate", "literal_error"),
    ("missing-bool", FIRE_CLEAN, ("expects_missing_information",), "no", "bool_type"),
    ("oracle-field", FIRE_CLEAN, ("conflicts_with",), [], "extra_forbidden"),
]


@pytest.mark.parametrize(
    ("instance", "path", "value", "code"),
    [case[1:] for case in INVALID_GOLD_CASES],
    ids=[case[0] for case in INVALID_GOLD_CASES],
)
def test_invalid_gold_is_rejected(
    instance: str, path: tuple[str | int, ...], value: object, code: str
) -> None:
    document = gold_document(instance)
    target: object = document
    for key in path[:-1]:
        target = target[key]  # type: ignore[index]  # navigating test JSON
    target[path[-1]] = value  # type: ignore[index]  # dict or list

    with pytest.raises(DevelopmentGoldValidationError) as raised:
        parse_development_gold(document)

    assert code in [violation.code for violation in raised.value.violations]
    assert raised.value.to_dict()["schema_id"] == "development_gold"


def test_final_recommendation_gold_cannot_expect_a_conflict() -> None:
    document = gold_document(FIRE_CONFLICTING)
    document.update(
        expected_decision="recommend_action", expected_terminal_status="final_recommendation"
    )

    with pytest.raises(DevelopmentGoldValidationError) as raised:
        parse_development_gold(document)

    assert [v.code for v in raised.value.violations] == ["GOLD_FINAL_WITH_UNRESOLVED_ITEMS"]


def _with_second_conflict(change: dict[str, object]) -> list[tuple[str, tuple[str | int, ...]]]:
    document = gold_document(FIRE_CONFLICTING)
    conflicts = document["expected_conflicts"]
    assert isinstance(conflicts, list)
    conflicts.append({**conflicts[0], **change})
    with pytest.raises(DevelopmentGoldValidationError) as raised:
        parse_development_gold(document)
    return [(v.code, v.loc) for v in raised.value.violations]


def test_duplicate_gold_conflict_ids_are_located() -> None:
    other_sides = {"evidence_ids_a": ["ev-report-guard-01"], "evidence_ids_b": ["ev-hd-201-high"]}

    assert _with_second_conflict(other_sides) == [
        ("DUPLICATE_COMPONENT_ID", ("expected_conflicts", 1, "conflict_id"))
    ]


def test_a_gold_conflict_over_the_same_sides_is_a_duplicate_in_either_order() -> None:
    first = gold_case(FIRE_CONFLICTING).expected_conflicts[0]
    swapped = {
        "conflict_id": "conflict-2",
        "evidence_ids_a": list(first.evidence_ids_b),
        "evidence_ids_b": list(first.evidence_ids_a),
    }

    assert _with_second_conflict(swapped) == [
        ("DUPLICATE_CONFLICT_EVIDENCE_SET", ("expected_conflicts", 1))
    ]


def test_gold_reader_checks_envelope_and_json() -> None:
    with pytest.raises(EnvelopeError):
        parse_development_gold({"schema_id": "development_gold", "schema_version": "1.1.0"})
    with pytest.raises(DevelopmentGoldValidationError):
        parse_development_gold([])
    text = (GOLD_ROOT / gold_path(FIRE_CLEAN)).read_text("utf-8")
    assert load_development_gold_json(text) == gold_case(FIRE_CLEAN)


# --- the package loader ------------------------------------------------------------


@pytest.fixture
def gold_copy(tmp_path: Path) -> Path:
    root = tmp_path / "dev_gold"
    # Preserve the original legacy-only validation fixture; coexistence is tested separately.
    shutil.copytree(GOLD_ROOT, root, ignore=shutil.ignore_patterns("r2"))
    return root


def problems(root: Path) -> list[tuple[str, str]]:
    with pytest.raises(DevelopmentGoldPackageError) as raised:
        load_development_gold_package(root, CATALOG, gold_version=GOLD_VERSION)
    assert raised.value.to_dict()["problems"]
    return [(problem.path, problem.code) for problem in raised.value.problems]


def test_package_reports_a_missing_case(gold_copy: Path) -> None:
    (gold_copy / gold_path(FIRE_CLEAN)).unlink()

    assert problems(gold_copy) == [(".", "MISSING_GOLD_CASE")]


def test_package_reports_every_problem_at_once(gold_copy: Path) -> None:
    (gold_copy / "notes.txt").write_text("x", "utf-8")
    (gold_copy / gold_path(FIRE_CLEAN)).write_text("{", "utf-8")
    renamed = f"fire-smoke-room-01/r1/renamed.{GOLD_VERSION}.json"
    (gold_copy / gold_path(FIRE_CONFLICTING)).rename(gold_copy / renamed)
    foreign = gold_document("fire-smoke-room-01.missing")
    foreign.update(scenario_version="r9")
    (gold_copy / "fire-smoke-room-01" / "r9").mkdir()
    (gold_copy / gold_path("fire-smoke-room-01.missing", "r9")).write_text(
        json.dumps(foreign), "utf-8"
    )
    leaked = gold_document("fire-smoke-room-01.delayed")
    leaked.update(relevant_evidence_ids=["ev-unknown"], required_evidence_ids=[])
    (gold_copy / gold_path("fire-smoke-room-01.delayed")).write_text(json.dumps(leaked), "utf-8")

    found = problems(gold_copy)

    assert found == [
        (gold_path(FIRE_CLEAN), "INVALID_ARTIFACT"),
        (gold_path("fire-smoke-room-01.delayed"), "GOLD_INSTANCE_MISMATCH"),
        (renamed, "PATH_IDENTITY_MISMATCH"),
        (gold_path("fire-smoke-room-01.missing", "r9"), "UNKNOWN_SCENARIO_INSTANCE"),
        ("notes.txt", "UNEXPECTED_FILE"),
        (".", "MISSING_GOLD_CASE"),
        (".", "MISSING_GOLD_CASE"),
        (".", "MISSING_GOLD_CASE"),
    ]


def test_package_rejects_another_gold_version(gold_copy: Path) -> None:
    with pytest.raises(DevelopmentGoldPackageError) as raised:
        load_development_gold_package(gold_copy, CATALOG, gold_version="dev-gold-r2")

    codes = {problem.code for problem in raised.value.problems}
    assert codes == {"UNEXPECTED_FILE", "MISSING_GOLD_CASE"}


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symbolic links unavailable")
def test_package_never_follows_symbolic_links(gold_copy: Path, tmp_path: Path) -> None:
    target = gold_copy / gold_path(FIRE_CLEAN)
    outside = tmp_path / "outside.json"
    target.rename(outside)
    try:
        target.symlink_to(outside)
    except OSError:
        pytest.skip("creating symbolic links is not permitted here")

    assert (gold_path(FIRE_CLEAN), "SYMLINK_NOT_ALLOWED") in problems(gold_copy)


def test_package_never_follows_windows_junctions(
    gold_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    junction = gold_copy / "fire-smoke-room-01"
    original = Path.is_junction
    monkeypatch.setattr(Path, "is_junction", lambda path: path == junction or original(path))

    found = problems(gold_copy)

    assert ("fire-smoke-room-01", "SYMLINK_NOT_ALLOWED") in found
    assert (gold_path(FIRE_CLEAN), "INVALID_ARTIFACT") not in found


def test_an_unreadable_case_is_one_problem_in_the_full_report(
    gold_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unreadable = gold_copy / gold_path(FIRE_CLEAN)
    original = Path.read_bytes

    def read_bytes(path: Path) -> bytes:
        if path == unreadable:
            raise PermissionError("denied")
        return original(path)

    (gold_copy / gold_path(FIRE_CONFLICTING)).write_text("{", encoding="utf-8")
    monkeypatch.setattr(Path, "read_bytes", read_bytes)

    found = problems(gold_copy)

    assert (gold_path(FIRE_CLEAN), "UNREADABLE_FILE") in found
    assert (gold_path(FIRE_CONFLICTING), "INVALID_ARTIFACT") in found


def _copy_legacy_scenario_sources(root: Path) -> None:
    # These legacy gold boundary tests retain their explicit two-base r1 corpus.
    for seed in CATALOG:
        target = root / seed.path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "scenarios" / seed.path, target)


def test_only_development_seeds_need_gold(gold_copy: Path, tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    _copy_legacy_scenario_sources(scenarios)
    seed_path = scenarios / "equipment" / "equipment-ahu-fan-fault-01" / "r1.json"
    seed = json.loads(seed_path.read_text("utf-8"))
    seed["split"] = "evaluation"
    seed_path.write_text(json.dumps(seed), "utf-8")
    catalog = load_seed_catalog(scenarios)

    with pytest.raises(DevelopmentGoldPackageError) as raised:
        load_development_gold_package(gold_copy, catalog, gold_version=GOLD_VERSION)

    found = {(problem.path.split("/")[0], problem.code) for problem in raised.value.problems}
    assert found == {("equipment-ahu-fan-fault-01", "UNKNOWN_SCENARIO_INSTANCE")}
    evaluation_instance = generate_variant(catalog.seeds[0].base, "clean").instance
    violations = gold_instance_violations(
        gold_case("equipment-ahu-fan-fault-01.clean"), evaluation_instance
    )
    assert [v.code for v in violations] == ["GOLD_FOR_NON_DEVELOPMENT_INSTANCE"]


def test_package_root_must_exist(tmp_path: Path) -> None:
    assert problems(tmp_path / "absent") == [(".", "GOLD_ROOT_NOT_FOUND")]


# --- gold never reaches scenario, ingestion or agent input --------------------------


def _imports_and_strings(path: Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text("utf-8"))
    imports: set[str] = set()
    strings: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.add(node.value)
    return imports, strings


def test_no_runtime_package_imports_or_names_the_gold() -> None:
    runtime_modules = [
        path
        for path in SOURCE_ROOT.rglob("*.py")
        if "evaluation" not in path.relative_to(SOURCE_ROOT).parts
    ]
    assert runtime_modules

    for path in runtime_modules:
        imports, strings = _imports_and_strings(path)
        gold_imports = {n for n in imports if n.startswith("incident_platform.evaluation")}
        assert not gold_imports, path
        assert not [s for s in strings if "dev_gold" in s or "development_gold" in s], path


def test_a_scenario_instance_cannot_carry_gold_fields() -> None:
    document = dump_scenario(INSTANCES[FIRE_CONFLICTING])
    case = gold_document(FIRE_CONFLICTING)
    for field in ("expected_decision", "expected_conflicts", "relevant_evidence_ids"):
        leaked = {**document, field: case[field]}

        with pytest.raises(ScenarioValidationError) as raised:
            parse_scenario(leaked)

        assert any(v.code == "extra_forbidden" for v in raised.value.violations)
    with pytest.raises(EnvelopeError):
        parse_scenario(case)


# --- scoring ----------------------------------------------------------------------


@pytest.mark.parametrize("instance", sorted(INSTANCES))
def test_the_expected_answer_scores_perfectly_on_every_instance(instance: str) -> None:
    row = score_attempt(gold_case(instance), attempt(instance))

    assert row.scorable and row.outcome == "valid" and row.violation_codes == ""
    assert row.validator_version == STRUCTURED_OUTPUT_VALIDATOR_VERSION
    assert row.output_schema_version == "1.0.0"
    assert row.metric_version == PILOT_METRIC_VERSION
    assert row.gold_review_status == "draft"
    assert (
        row.decision_correctness,
        row.evidence_grounding_precision,
        row.evidence_grounding_recall,
        row.conflict_precision,
        row.conflict_recall,
        row.missing_information_detection_correct,
    ) == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("failure_class", ["timeout", "provider_error", "cancelled"])
def test_attempts_without_output_stay_as_failed_rows(failure_class: str) -> None:
    row = score_attempt(gold_case(FIRE_CLEAN), attempt(failure_class=failure_class))

    assert (row.outcome, row.scorable, row.validator_version) == (failure_class, False, None)
    assert row.decision_correctness is None and row.recommended_decision is None
    assert (
        row.duration_availability,
        row.provider_latency_availability,
        row.input_tokens_availability,
    ) == ("reported", "not_reported", "not_reported")


def test_a_failure_after_output_is_not_validated_or_scored() -> None:
    row = score_attempt(
        gold_case(FIRE_CLEAN),
        attempt(failure_class="runner_error", raw_output=output_text(gold_case(FIRE_CLEAN))),
    )

    assert (row.outcome, row.scorable, row.validator_version) == ("runner_error", False, None)


@pytest.mark.parametrize(
    ("raw_output", "codes"),
    [
        ("not json", "INVALID_JSON"),
        (
            output_text(gold_case(FIRE_CLEAN)).replace("recommend_action", "evacuate"),
            "UNKNOWN_DECISION_VALUE",
        ),
        (output_text(gold_case(FIRE_CLEAN), run_id="run-other"), "RUN_ID_MISMATCH"),
        (
            output_text(gold_case(FIRE_CLEAN), cite=("ev-report-guard-02-clear",)),
            "UNDELIVERED_EVIDENCE_REFERENCE",
        ),
    ],
    ids=["malformed", "schema-invalid", "other-run", "undelivered-evidence"],
)
def test_invalid_outputs_stay_as_rows_with_their_codes(raw_output: str, codes: str) -> None:
    row = score_attempt(
        gold_case(FIRE_CLEAN),
        attempt(failure_class="invalid_output", raw_output=raw_output),
    )

    assert (row.outcome, row.scorable, row.violation_codes) == ("invalid_output", False, codes)
    assert row.validator_version == STRUCTURED_OUTPUT_VALIDATOR_VERSION
    assert row.output_schema_version is None and row.decision_correctness is None


def test_the_scorer_and_the_run_record_must_agree_on_validity() -> None:
    gold = gold_case(FIRE_CLEAN)
    with pytest.raises(ScoringInputError) as said_invalid:
        score_attempt(gold, attempt(failure_class="invalid_output", raw_output=output_text(gold)))
    with pytest.raises(ScoringInputError) as said_valid:
        score_attempt(gold, attempt(raw_output="not json"))

    assert said_invalid.value.code == said_valid.value.code == "VALIDATION_DISAGREEMENT"


def test_gold_of_another_instance_is_refused() -> None:
    with pytest.raises(ScoringInputError) as raised:
        score_attempt(gold_case(EQUIPMENT_CONFLICTING), attempt(FIRE_CLEAN))

    assert raised.value.code == "GOLD_ATTEMPT_MISMATCH"


@pytest.mark.parametrize(
    ("override", "code"),
    [
        ({"repetition_index": 0}, "greater_than_equal"),
        ({"repetition_index": -3}, "greater_than_equal"),
        ({"repetition_index": True}, "int_type"),
        ({"duration_ms": -50}, "greater_than_equal"),
        ({"provider_latency_ms": True}, "int_type"),
        ({"input_tokens": True}, "int_type"),
        ({"delivered_evidence_ids": "ev-sd-201-alarm"}, "frozen_set_type"),
        ({"configuration": "B5"}, "literal_error"),
        ({"retry_of_run_id": "run-1"}, "SELF_RETRY"),
        ({"max_raw_output_chars": 0}, "greater_than_equal"),
    ],
)
def test_attempt_metadata_is_strict(override: dict[str, object], code: str) -> None:
    with pytest.raises(ValidationError) as raised:
        attempt(**override)  # type: ignore[arg-type]  # rejected input

    assert code in [violation.code for violation in violations_from_pydantic(raised.value)]


def test_unvalidated_inputs_are_revalidated() -> None:
    gold = gold_case(FIRE_CLEAN)
    bad = PilotAttempt.model_construct(**{**dict(attempt()), "repetition_index": 0})

    with pytest.raises(ValidationError):
        score_attempt(gold, bad)


def test_conflicts_match_by_evidence_sides_not_by_model_ids() -> None:
    gold = gold_case(FIRE_CONFLICTING)
    sides = ["ev-report-guard-02-clear", "ev-cam-2f-03-smoke"]
    one_side = ["ev-sd-201-alarm", "ev-cam-2f-03-smoke"]

    def conflict(conflict_id: str, cited: list[str]) -> dict[str, object]:
        return {
            "conflict_id": conflict_id,
            "propositions": ["Smoke.", "No smoke."],
            "evidence_refs": [{"evidence_id": e} for e in cited],
        }

    def scored(conflicts: list[dict[str, object]]) -> tuple[float | None, float | None]:
        raw = output_text(gold, conflicts=conflicts)
        row = score_attempt(gold, attempt(FIRE_CONFLICTING, raw_output=raw))
        return row.conflict_precision, row.conflict_recall

    assert scored([conflict("smoke-vs-guard", sides)]) == (1.0, 1.0)
    assert scored([conflict("sensor-vs-camera", one_side)]) == (0.0, 0.0)
    assert scored([conflict("a", sides), conflict("b", sides)]) == (0.5, 1.0)
    assert scored([]) == (0.0, 0.0)


def test_a_conflict_where_gold_expects_none_lowers_precision_only() -> None:
    gold = gold_case(FIRE_CLEAN)
    raw = output_text(
        gold,
        decision="human_handoff",
        conflicts=[
            {
                "conflict_id": "c",
                "propositions": ["A.", "B."],
                "evidence_refs": [{"evidence_id": "ev-sd-201-alarm"}],
            }
        ],
    )

    row = score_attempt(gold, attempt(raw_output=raw))

    assert (row.conflict_precision, row.conflict_recall, row.decision_correctness) == (
        0.0,
        1.0,
        0.0,
    )


def test_citing_stale_or_irrelevant_evidence_lowers_grounding_precision() -> None:
    instance = "fire-smoke-room-01.stale_irrelevant"
    gold = gold_case(instance)
    cite = (*gold.required_evidence_ids, "ev-sd-201-test-alarm")

    row = score_attempt(gold, attempt(instance, raw_output=output_text(gold, cite=cite)))

    assert (row.evidence_grounding_precision, row.evidence_grounding_recall) == (0.8, 1.0)


def test_citing_nothing_scores_zero_grounding() -> None:
    gold = gold_case(FIRE_CLEAN)

    row = score_attempt(gold, attempt(raw_output=output_text(gold, cite=())))

    assert (row.evidence_grounding_precision, row.evidence_grounding_recall) == (0.0, 0.0)


def test_missing_information_is_scored_as_detection() -> None:
    gold = gold_case(EQUIPMENT_CONFLICTING)
    handoff = output_text(gold, decision="human_handoff", missing=False)

    row = score_attempt(gold, attempt(EQUIPMENT_CONFLICTING, raw_output=handoff))

    assert (row.missing_information_detected, row.missing_information_detection_correct) == (
        False,
        0.0,
    )
    assert row.decision_correctness == 0.0


# --- CSV and stability -------------------------------------------------------------


def _rows() -> list[PilotMetricRow]:
    gold = gold_case(FIRE_CLEAN)
    return [
        score_attempt(gold, attempt(run_id="run-c", repetition_index=3, failure_class="timeout")),
        score_attempt(
            gold,
            attempt(
                run_id="run-b",
                repetition_index=2,
                failure_class="invalid_output",
                raw_output="not json",
            ),
        ),
        score_attempt(gold, attempt(run_id="run-a", raw_output=output_text(gold, run_id="run-a"))),
    ]


def test_csv_keeps_failed_rows_and_is_byte_stable() -> None:
    rows = _rows()

    text = serialize_pilot_scores_csv(rows, include_draft_gold=True)

    assert text == serialize_pilot_scores_csv(reversed(rows), include_draft_gold=True)
    lines = text.splitlines()
    header = lines[0].split(",")
    for column in (
        "run_id",
        "scenario_instance_id",
        "evidence_variant",
        "repetition_index",
        "metric_version",
        "gold_version",
        "gold_review_status",
        "configuration",
        "scenario_version",
        "validator_version",
        "outcome",
    ):
        assert column in header
    assert [line.split(",")[0] for line in lines[1:]] == ["run-a", "run-b", "run-c"]
    first = dict(zip(header, lines[1].split(","), strict=True))
    third = dict(zip(header, lines[3].split(","), strict=True))
    assert (first["scorable"], first["input_tokens"], first["decision_correctness"]) == (
        "true",
        "",
        "1.0",
    )
    assert (third["outcome"], third["scorable"], third["validator_version"]) == (
        "timeout",
        "false",
        "",
    )


def test_stability_counts_failed_repeats() -> None:
    (summary,) = summarize_stability(_rows(), expected_repetitions=3)

    assert (summary.attempts, summary.scorable_attempts, summary.complete) == (3, 1, True)
    assert summary.terminal_equivalence == pytest.approx(1 / 3)
    assert summary.terminal_equivalence_valid_only == 1.0
    assert summary.decision_accuracy == pytest.approx(1 / 3)
    assert summary.decision_correctness_variance == pytest.approx(2 / 9)
    assert summary.metric_version == PILOT_METRIC_VERSION
    assert summary.validator_version == STRUCTURED_OUTPUT_VALIDATOR_VERSION


def test_stability_uses_the_final_attempt_of_a_retried_repetition() -> None:
    gold = gold_case(FIRE_CLEAN)
    rows = [
        score_attempt(gold, attempt(run_id="run-1", failure_class="timeout")),
        score_attempt(
            gold,
            attempt(
                run_id="run-2",
                retry_of_run_id="run-1",
                raw_output=output_text(gold, run_id="run-2"),
            ),
        ),
    ]

    (summary,) = summarize_stability(rows, expected_repetitions=3)

    assert (summary.attempts, summary.complete, summary.terminal_equivalence) == (1, False, 1.0)


def test_stability_groups_and_checks_repetitions() -> None:
    rows = _rows()
    other = [
        score_attempt(
            gold_case(FIRE_CLEAN), attempt(configuration="B2", failure_class="timeout")
        )
    ]

    summaries = summarize_stability([*rows, *other], expected_repetitions=3)

    found = [(s.configuration, s.attempts, s.terminal_equivalence_valid_only) for s in summaries]
    assert found == [("B1", 3, 1.0), ("B2", 1, None)]
    stable = serialize_stability_csv(reversed(summaries), include_draft_gold=True)
    assert stable == serialize_stability_csv(summaries, include_draft_gold=True)
    assert stable.splitlines()[1].startswith("b1-dev-pilot,smoke-1,B1,fire-smoke-room-01,r1,")
    with pytest.raises(ScoringInputError) as duplicate:
        summarize_stability([*rows, replace(rows[0], run_id="run-z")], expected_repetitions=3)
    assert duplicate.value.code == "DUPLICATE_REPETITION"
    with pytest.raises(ScoringInputError) as repeated:
        summarize_stability([*rows, rows[0]], expected_repetitions=3)
    assert repeated.value.code == "DUPLICATE_RUN_ID"
    for bad in (0, True):
        with pytest.raises(ValueError):
            summarize_stability(rows, expected_repetitions=bad)


@pytest.mark.parametrize(
    "change",
    [{"gold_version": "dev-gold-r2"}, {"validator_version": "structured-output-validator-r2"}],
    ids=["gold", "validator"],
)
def test_stability_refuses_a_group_with_mixed_gold(change: dict[str, str]) -> None:
    rows = _rows()
    reviewed = replace(rows[0], **change)

    with pytest.raises(ScoringInputError) as raised:
        summarize_stability([*rows[1:], reviewed], expected_repetitions=3)

    assert raised.value.code == "MIXED_GROUP"


def test_package_is_an_immutable_mapping() -> None:
    assert isinstance(PACKAGE, DevelopmentGoldPackage)
    with pytest.raises(TypeError):
        PACKAGE.cases[("x", "r1")] = gold_case(FIRE_CLEAN)  # type: ignore[index]  # read-only view


# --- review of #89 -------------------------------------------------------------------


def test_coexisting_scenario_versions_each_need_their_own_gold(
    gold_copy: Path, tmp_path: Path
) -> None:
    scenarios = tmp_path / "scenarios"
    _copy_legacy_scenario_sources(scenarios)
    seed = scenarios / "fire" / "fire-smoke-room-01"
    second = json.loads((seed / "r1.json").read_text("utf-8"))
    second["scenario_version"] = "r2"
    (seed / "r2.json").write_text(json.dumps(second), "utf-8")
    catalog = load_seed_catalog(scenarios)

    with pytest.raises(DevelopmentGoldPackageError) as raised:
        load_development_gold_package(gold_copy, catalog, gold_version=GOLD_VERSION)
    missing = sorted(p.detail for p in raised.value.problems if p.code == "MISSING_GOLD_CASE")
    assert missing == sorted(
        f"fire-smoke-room-01.{v}@r2" for v in EVIDENCE_VARIANTS
    )

    (gold_copy / "fire-smoke-room-01" / "r2").mkdir()
    for variant in EVIDENCE_VARIANTS:
        document = gold_document(f"fire-smoke-room-01.{variant}")
        document["scenario_version"] = "r2"
        (gold_copy / gold_path(f"fire-smoke-room-01.{variant}", "r2")).write_text(
            json.dumps(document), "utf-8"
        )
    package = load_development_gold_package(gold_copy, catalog, gold_version=GOLD_VERSION)

    assert len(package.cases) == 18
    assert package.case_for(FIRE_CLEAN, "r1").scenario_version == "r1"
    assert package.case_for(FIRE_CLEAN, "r2").scenario_version == "r2"


def _failed(run_id: str, **changes: object) -> PilotMetricRow:
    base = score_attempt(gold_case(FIRE_CLEAN), attempt(run_id=run_id, failure_class="timeout"))
    return replace(base, **changes)  # type: ignore[arg-type]  # test rows


def _valid(run_id: str, retry_of: str | None = None) -> PilotMetricRow:
    gold = gold_case(FIRE_CLEAN)
    return score_attempt(
        gold,
        attempt(run_id=run_id, retry_of_run_id=retry_of, raw_output=output_text(gold, run_id=run_id)),
    )


@pytest.mark.parametrize(
    ("rows", "code"),
    [
        (lambda: [_valid("run-b", retry_of="run-unknown")], "RETRY_TARGET_MISSING"),
        (lambda: [_failed("run-a", repetition_index=2), _valid("run-b", retry_of="run-a")],
         "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", configuration="B2"), _valid("run-b", retry_of="run-a")],
         "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", incident_id="inc-other"), _valid("run-b", retry_of="run-a")],
         "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", config_id="config-2"), _valid("run-b", retry_of="run-a")],
         "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", batch_id="smoke-2"), _valid("run-b", retry_of="run-a")],
         "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", shared_factors_fingerprint=FINGERPRINT_A),
                  _valid("run-b", retry_of="run-a")], "CROSS_GROUP_RETRY"),
        (lambda: [_failed("run-a", delivered_evidence_ids="ev-sd-201-alarm"),
                  _valid("run-b", retry_of="run-a")], "CROSS_GROUP_RETRY"),
        (lambda: [_valid("run-a"), _valid("run-b", retry_of="run-a")], "RETRY_OF_VALID_ATTEMPT"),
        (lambda: [_failed("run-a"), _valid("run-b", retry_of="run-a"),
                  _failed("run-c", retry_of_run_id="run-a")], "RETRY_FORK"),
        (lambda: [_failed("run-a", retry_of_run_id="run-b"),
                  _failed("run-b", retry_of_run_id="run-a")], "RETRY_CYCLE"),
    ],
    ids=["missing-predecessor", "other-repetition", "other-configuration", "other-incident",
         "other-config-id", "other-batch", "other-shared-factors", "other-input", "retry-of-valid", "fork", "cycle"],
)
def test_retry_lineage_is_validated_before_superseding(
    rows: Callable[[], list[PilotMetricRow]], code: str
) -> None:
    with pytest.raises(ScoringInputError) as raised:
        summarize_stability(rows(), expected_repetitions=3)

    assert raised.value.code == code


def test_a_valid_retry_chain_supersedes_only_its_own_predecessors() -> None:
    rows = [
        _failed("run-a"),
        _failed("run-b", retry_of_run_id="run-a"),
        _valid("run-c", retry_of="run-b"),
    ]

    (summary,) = summarize_stability(rows, expected_repetitions=1)

    assert (summary.attempts, summary.scorable_attempts, summary.complete) == (1, 1, True)


FINGERPRINT_A = "a" * 64
FINGERPRINT_B = "b" * 64


@pytest.mark.parametrize(
    ("fingerprints", "comparability", "fingerprint"),
    [
        ((FINGERPRINT_A,) * 3, "comparable", FINGERPRINT_A),
        ((None,) * 3, "unverified", None),
        ((FINGERPRINT_A, FINGERPRINT_A, FINGERPRINT_B), "not_comparable", None),
        ((FINGERPRINT_A, None, FINGERPRINT_A), "not_comparable", None),
    ],
    ids=["one-fingerprint", "none-recorded", "two-fingerprints", "fingerprint-and-gap"],
)
def test_stability_aggregates_only_attempts_with_one_set_of_shared_factors(
    fingerprints: tuple[str | None, ...], comparability: str, fingerprint: str | None
) -> None:
    rows = [replace(row, shared_factors_fingerprint=value)
            for row, value in zip(_rows(), fingerprints, strict=True)]

    (summary,) = summarize_stability(rows, expected_repetitions=3)

    assert (summary.comparability, summary.shared_factors_fingerprint) == (
        comparability, fingerprint)
    assert summary.attempts == 3
    aggregated = (summary.terminal_equivalence, summary.decision_accuracy,
                  summary.decision_correctness_variance)
    if comparability == "not_comparable":
        assert aggregated == (None, None, None)
        assert summary.terminal_equivalence_valid_only is None
    else:
        assert None not in aggregated


def test_call_counts_are_copied_and_unreported_ones_stay_null() -> None:
    row = score_attempt(gold_case(FIRE_CLEAN), attempt())

    assert (row.agent_calls, row.llm_calls, row.tool_calls, row.retrieval_calls) == (
        1, 1, 0, None)
    assert (row.tool_calls_availability, row.retrieval_calls_availability) == (
        "reported", "not_reported")


def test_conflict_matching_finds_the_largest_one_to_one_pairing() -> None:
    gold = gold_case(FIRE_CONFLICTING)
    first = gold.expected_conflicts[0]
    # A second gold conflict over a different pair of sides.
    second = {"conflict_id": "conflict-2", "evidence_ids_a": ["ev-report-guard-01"],
              "evidence_ids_b": ["ev-hd-201-high"]}
    document = gold_document(FIRE_CONFLICTING)
    document["expected_conflicts"] = [*document["expected_conflicts"], second]  # type: ignore[misc]  # test JSON
    two = parse_development_gold(document)
    a, b = first.evidence_ids_a[0], first.evidence_ids_b[0]
    # c-1 can pair with either gold conflict, c-2 only with the first: a first-fit
    # in conflict_id order would give c-1 the first and leave c-2 unmatched.
    conflicts = [
        {"conflict_id": "c-1", "propositions": ["x", "y"], "evidence_refs": [
            {"evidence_id": e} for e in (a, b, "ev-report-guard-01", "ev-hd-201-high")]},
        {"conflict_id": "c-2", "propositions": ["x", "y"], "evidence_refs": [
            {"evidence_id": e} for e in (a, b)]},
    ]

    row = score_attempt(two, attempt(
        FIRE_CONFLICTING, raw_output=output_text(two, conflicts=conflicts)))

    assert (row.conflict_precision, row.conflict_recall) == (1.0, 1.0)


def _final(instance: str, run_id: str, decision: str | None) -> PilotMetricRow:
    gold = gold_case(instance)
    if decision is None:
        return score_attempt(gold, attempt(instance, run_id=run_id, failure_class="timeout"))
    text = output_text(gold, run_id=run_id, decision=decision)  # type: ignore[arg-type]
    return score_attempt(gold, attempt(instance, run_id=run_id, raw_output=text))


def test_handoff_precision_recall_and_f1_over_final_attempts() -> None:
    rows = [
        _final(FIRE_CONFLICTING, "r1", "human_handoff"),  # expected handoff: TP
        _final(FIRE_CONFLICTING, "r2", None),  # expected, but failed: FN
        _final(FIRE_CLEAN, "r3", "human_handoff"),  # not expected: FP
        _final(FIRE_CLEAN, "r4", "recommend_action"),  # TN
        _final(EQUIPMENT_CONFLICTING, "r5", "request_information"),  # TN
    ]

    (summary,) = summarize_handoff(rows)

    assert (summary.true_positives, summary.false_positives, summary.false_negatives,
            summary.true_negatives, summary.final_attempts) == (1, 1, 1, 2, 5)
    assert (summary.handoff_precision, summary.handoff_recall) == (0.5, 0.5)
    assert summary.handoff_f1 == pytest.approx(0.5)
    assert summary.gold_review_status == "draft"
    with pytest.raises(ScoringInputError):
        serialize_handoff_csv([summary], include_draft_gold=False)
    assert serialize_handoff_csv([summary], include_draft_gold=True).count("\n") == 2


def test_handoff_uses_only_the_final_attempt_and_empty_conventions() -> None:
    retried = [
        _final(FIRE_CLEAN, "r1", None),
        replace(_final(FIRE_CLEAN, "r2", "recommend_action"), retry_of_run_id="r1"),
    ]

    (summary,) = summarize_handoff(retried)

    # One final attempt, nothing expected or predicted: precision and recall are 1.
    assert (summary.final_attempts, summary.true_negatives) == (1, 1)
    assert (summary.handoff_precision, summary.handoff_recall, summary.handoff_f1) == (
        1.0, 1.0, 1.0)


def test_handoff_refuses_mixed_gold_versions() -> None:
    rows = [_final(FIRE_CLEAN, "r1", "recommend_action"),
            replace(_final(FIRE_CLEAN, "r2", "recommend_action"), gold_version="dev-gold-r2")]

    with pytest.raises(ScoringInputError) as raised:
        summarize_handoff(rows)

    assert raised.value.code == "MIXED_GROUP"


def test_two_batches_never_share_a_stability_group() -> None:
    rows = _rows()
    other_batch = [replace(row, run_id=f"{row.run_id}-b2", batch_id="smoke-2") for row in rows]

    summaries = summarize_stability([*rows, *other_batch], expected_repetitions=3)

    assert [(s.batch_id, s.attempts, s.complete) for s in summaries] == [
        ("smoke-1", 3, True),
        ("smoke-2", 3, True),
    ]


def test_a_completed_attempt_must_keep_its_output() -> None:
    with pytest.raises(ValidationError) as raised:
        PilotAttempt.model_validate({**dict(attempt()), "raw_output": None})

    assert "MISSING_RAW_OUTPUT" in [v.code for v in violations_from_pydantic(raised.value)]


def test_an_empty_completion_stays_as_an_unvalidated_invalid_output_row() -> None:
    row = score_attempt(gold_case(FIRE_CLEAN), attempt(failure_class="invalid_output"))

    assert (row.outcome, row.violation_codes, row.scorable) == (
        "invalid_output", "EMPTY_COMPLETION", False)
    assert row.validator_version is None and row.decision_correctness is None
    assert ",invalid_output,EMPTY_COMPLETION," in serialize_pilot_scores_csv(
        [row], include_draft_gold=True)


def test_the_scorer_reapplies_the_frozen_output_bound() -> None:
    gold = gold_case(FIRE_CLEAN)
    text = output_text(gold)
    bounded = {"max_raw_output_chars": len(text) - 1}

    row = score_attempt(
        gold, attempt(raw_output=text, failure_class="invalid_output", **bounded))
    with pytest.raises(ScoringInputError) as raised:
        score_attempt(gold, attempt(raw_output=text, **bounded))

    assert row.violation_codes == "OUTPUT_TOO_LARGE"
    assert raised.value.code == "VALIDATION_DISAGREEMENT"


def test_draft_gold_is_not_reportable_unless_included_explicitly() -> None:
    rows = _rows()
    reviewed = [replace(row, gold_review_status="reviewed") for row in rows]
    summaries = summarize_stability(rows, expected_repetitions=3)

    with pytest.raises(ScoringInputError) as raised:
        serialize_pilot_scores_csv(rows, include_draft_gold=False)
    assert raised.value.code == "DRAFT_GOLD_NOT_REPORTABLE"
    with pytest.raises(ScoringInputError):
        serialize_stability_csv(summaries, include_draft_gold=False)
    assert serialize_pilot_scores_csv(reviewed, include_draft_gold=False).count("\n") == 4


def test_duration_and_provider_latency_are_separate_columns() -> None:
    row = score_attempt(
        gold_case(FIRE_CLEAN), attempt(failure_class="timeout", provider_latency_ms=900)
    )

    assert (row.duration_ms, row.provider_latency_ms) == (1200, 900)
    header = serialize_pilot_scores_csv([row], include_draft_gold=True).splitlines()[0].split(",")
    assert {"duration_ms", "provider_latency_ms"} <= set(header)
    assert "latency_ms" not in header


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes unavailable")
def test_package_reports_a_file_that_is_not_regular(gold_copy: Path) -> None:
    os.mkfifo(gold_copy / "fire-smoke-room-01" / "pipe")

    assert ("fire-smoke-room-01/pipe", "UNEXPECTED_FILE") in problems(gold_copy)
