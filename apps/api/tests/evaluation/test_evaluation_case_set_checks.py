"""Check the make-up of a test set for final evaluation."""

import json
from pathlib import Path

import pytest

from incident_platform.evaluation.check_case_sets import (
    CaseSetError,
    Selection,
    check_evaluation_case_sets,
)
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.loader import load_scenario_base_json

REPO = Path(__file__).resolve().parents[4]


def _candidate_catalog(
    root: Path,
) -> tuple[ValidatedCatalog, tuple[Selection, ...], tuple[Selection, ...]]:
    templates = {
        "fire": load_scenario_base_json(
            (REPO / "scenarios/fire/smoke_in_room/reports_with_copies.json").read_bytes()
        ),
        "equipment": load_scenario_base_json(
            (REPO / "scenarios/equipment/air_handler_fan_fault/reports_with_copies.json").read_bytes()
        ),
    }
    sample: list[Selection] = []
    evaluation: list[Selection] = []
    for family, template in templates.items():
        for index in range(12):
            split = "sample" if index < 4 else "evaluation"
            scenario_id = f"{family}-corpus-{index + 1:02d}"
            document = template.model_dump(mode="json", exclude_unset=True)
            document.update(
                scenario_id=scenario_id,
                scenario_input_id="sample_reports",
                split=split,
                difficulty=("simple", "medium", "complex")[index // 4],
            )
            path = root / family / scenario_id / "sample_reports.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(document), encoding="utf-8")
            (sample if split == "sample" else evaluation).append(
                (scenario_id, "sample_reports")
            )
    return load_seed_catalog(root), tuple(sample), tuple(evaluation)


def test_complete_evaluation_set_passes_without_granting_approval(tmp_path: Path) -> None:
    catalog, sample, evaluation = _candidate_catalog(tmp_path / "scenarios")

    result = check_evaluation_case_sets(
        catalog, sample=sample, evaluation=evaluation
    )

    assert (result.base_count, result.instance_count) == (24, 144)
    assert dict(result.family_counts) == {"equipment_utility": 12, "fire_smoke": 12}
    assert all(count == 4 for _, _, count in result.family_difficulty_counts)
    assert not hasattr(result, "expected_answers") and not hasattr(result, "approval_id")


def test_review_cases_do_not_count_toward_final_evaluation() -> None:
    from incident_platform.scenario.case_sets import EXTENDED_CASE_SET, case_set_sources

    catalog = load_seed_catalog(REPO / "scenarios")
    with pytest.raises(CaseSetError) as caught:
        check_evaluation_case_sets(
            catalog,
            sample=case_set_sources(EXTENDED_CASE_SET),
            evaluation=(),
        )
    codes = {problem.code for problem in caught.value.problems}
    assert "EVALUATION_BASE_COUNT" in codes
    assert "FAMILY_BASE_COUNT" in codes


def test_split_mismatch_and_cross_split_reuse_fail_closed(tmp_path: Path) -> None:
    catalog, sample, evaluation = _candidate_catalog(tmp_path / "scenarios")
    reused = (*evaluation[:-1], sample[0])

    with pytest.raises(CaseSetError) as caught:
        check_evaluation_case_sets(catalog, sample=sample, evaluation=reused)

    codes = {problem.code for problem in caught.value.problems}
    assert {"CROSS_SPLIT_BASE_REUSE", "SOURCE_SPLIT_MISMATCH"} <= codes
