"""Structural #132 preflight only; fixtures do not author or approve EVAL content."""

import json
from pathlib import Path

import pytest

from incident_platform.evaluation.corpus_preflight import (
    CorpusPreflightError,
    Selection,
    preflight_evaluation_corpus,
)
from incident_platform.scenario.catalog import ValidatedCatalog, load_seed_catalog
from incident_platform.scenario.loader import load_scenario_base_json

REPO = Path(__file__).resolve().parents[3]


def _candidate_catalog(
    root: Path,
) -> tuple[ValidatedCatalog, tuple[Selection, ...], tuple[Selection, ...]]:
    templates = {
        "fire": load_scenario_base_json(
            (REPO / "scenarios/fire/fire-smoke-room-01/r2.json").read_bytes()
        ),
        "equipment": load_scenario_base_json(
            (REPO / "scenarios/equipment/equipment-ahu-fan-fault-01/r2.json").read_bytes()
        ),
    }
    development: list[Selection] = []
    evaluation: list[Selection] = []
    for family, template in templates.items():
        for index in range(12):
            split = "development" if index < 4 else "evaluation"
            scenario_id = f"{family}-corpus-{index + 1:02d}"
            document = template.model_dump(mode="json", exclude_unset=True)
            document.update(
                scenario_id=scenario_id,
                scenario_version="r1",
                split=split,
                difficulty=("simple", "medium", "complex")[index // 4],
            )
            path = root / family / scenario_id / "r1.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(document), encoding="utf-8")
            (development if split == "development" else evaluation).append(
                (scenario_id, "r1")
            )
    return load_seed_catalog(root), tuple(development), tuple(evaluation)


def test_exact_24_base_candidate_passes_without_creating_freeze_authority(tmp_path: Path) -> None:
    catalog, development, evaluation = _candidate_catalog(tmp_path / "scenarios")

    result = preflight_evaluation_corpus(
        catalog, development=development, evaluation=evaluation
    )

    assert (result.base_count, result.instance_count) == (24, 144)
    assert dict(result.family_counts) == {"equipment_utility": 12, "fire_smoke": 12}
    assert all(count == 4 for _, _, count in result.family_difficulty_counts)
    assert not hasattr(result, "gold") and not hasattr(result, "freeze_id")


def test_current_dev_only_catalog_cannot_be_mistaken_for_eval_freeze() -> None:
    from incident_platform.scenario.development_release import DEVELOPMENT_RELEASES

    catalog = load_seed_catalog(REPO / "scenarios")
    with pytest.raises(CorpusPreflightError) as caught:
        preflight_evaluation_corpus(
            catalog,
            development=DEVELOPMENT_RELEASES["dev8-r1"],
            evaluation=(),
        )
    codes = {problem.code for problem in caught.value.problems}
    assert "EVALUATION_BASE_COUNT" in codes
    assert "FAMILY_BASE_COUNT" in codes


def test_split_mismatch_and_cross_split_reuse_fail_closed(tmp_path: Path) -> None:
    catalog, development, evaluation = _candidate_catalog(tmp_path / "scenarios")
    reused = (*evaluation[:-1], development[0])

    with pytest.raises(CorpusPreflightError) as caught:
        preflight_evaluation_corpus(catalog, development=development, evaluation=reused)

    codes = {problem.code for problem in caught.value.problems}
    assert {"CROSS_SPLIT_BASE_REUSE", "SOURCE_SPLIT_MISMATCH"} <= codes
