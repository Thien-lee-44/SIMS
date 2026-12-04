"""Check the selected cases, their order and their event times."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copytree

import pytest
from workflow_plan_setup import observed_template

from incident_platform.contracts.raw_evidence import CASE_SOURCE_PROFILE_CHANGED, RawSourceError
from incident_platform.evaluation.case_answers import (
    SavedCaseReviewSource,
    load_reviewed_expected_results,
)
from incident_platform.evaluation.case_review import ReviewInputError
from incident_platform.experiments.inputs.build_plan import build_selected_b4_plans
from incident_platform.experiments.sources.case_catalog import find_case_key, load_comparison_cases
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.sop.source_profile import (
    RESEARCH_COMPARISON,
    SELECTED_SOURCES_PATH,
    SOURCE_CHECK,
    SourceProfilePurpose,
    install_case_sources,
)

_REPO = Path(__file__).resolve().parents[4]
_CASE_IDS = (
    "smoke-in-corridor-complete-evidence",
    "smoke-in-several-areas-complete-evidence",
    "smoke-near-power-panel-complete-evidence",
    "air-handler-fan-fault-complete-evidence",
    "weak-cooling-complete-evidence",
    "smoke-in-several-areas-late-evidence",
    "smoke-near-power-panel-late-evidence",
    "weak-cooling-late-evidence",
    "power-and-cooling-faults-late-evidence",
    "backup-power-fault-late-evidence",
    "smoke-near-power-panel-copied-evidence",
    "smoke-in-room-copied-evidence",
    "smoke-in-corridor-copied-evidence",
    "air-handler-fan-fault-copied-evidence",
    "weak-cooling-copied-evidence",
    "smoke-in-corridor-old-and-unrelated-evidence",
    "smoke-in-several-areas-old-and-unrelated-evidence",
    "weak-cooling-old-and-unrelated-evidence",
    "power-and-cooling-faults-old-and-unrelated-evidence",
    "backup-power-fault-old-and-unrelated-evidence",
    "smoke-in-several-areas-missing-evidence",
    "smoke-near-power-panel-missing-evidence",
    "smoke-in-room-missing-evidence",
    "backup-power-fault-missing-evidence",
    "air-handler-fan-fault-missing-evidence",
    "smoke-in-room-conflicting-evidence",
    "smoke-in-corridor-conflicting-evidence",
    "power-and-cooling-faults-conflicting-evidence",
    "backup-power-fault-conflicting-evidence",
    "air-handler-fan-fault-conflicting-evidence",
)


def test_selected_cases_keep_reviewed_order_and_event_times() -> None:
    cases = load_comparison_cases(_REPO)
    assert tuple(case.case_id for case in cases) == _CASE_IDS
    assert Counter(case.family for case in cases) == {"fire_smoke": 15, "equipment_utility": 15}
    assert {case.scenario_input_id for case in cases} == {REPORTS_WITH_COPIES}
    assert len({case.scenario_id for case in cases}) == 8
    for case in cases:
        chronology = [event.received_offset_ms for event in case.scenario.events]
        assert chronology == sorted(chronology) and chronology
        assert case.scenario.split == "sample"
        assert case.case_id == case.scenario.scenario_instance_id


def test_changed_case_bytes_stop_source_setup(tmp_path: Path) -> None:
    selection = tmp_path / SELECTED_SOURCES_PATH
    selection.parent.mkdir(parents=True)
    selection.write_bytes((_REPO / SELECTED_SOURCES_PATH).read_bytes())
    profile_path = json.loads(selection.read_bytes())["profile"]["path"]
    profile = tmp_path / profile_path
    profile.write_bytes((_REPO / profile_path).read_bytes() + b"\n")
    with pytest.raises(RawSourceError) as caught:
        load_comparison_cases(tmp_path)
    assert caught.value.code == CASE_SOURCE_PROFILE_CHANGED


def test_comparison_uses_the_selected_source_file_and_case_order(tmp_path: Path) -> None:
    for directory in ("digital_twin", "scenarios", "sops"):
        copytree(_REPO / directory, tmp_path / directory)
    selection_path = tmp_path / SELECTED_SOURCES_PATH
    selection_path.parent.mkdir(parents=True)
    selection = json.loads((_REPO / SELECTED_SOURCES_PATH).read_bytes())
    original = (_REPO / selection["profile"]["path"]).read_bytes()
    replacement = "run_data/source_profiles/another_source_settings.json"
    different_bytes = original.rstrip() + b"\n\n"
    (tmp_path / replacement).write_bytes(different_bytes)
    selection["profile"] = {"path": replacement, "sha256": sha256(different_bytes).hexdigest()}
    for case in selection["comparison_cases"]:
        if case["evidence_variant"] == BASE_REPORTS and case["scenario_id"] in {
            "smoke_in_corridor", "smoke_near_power_panel",
        }:
            case["b4_check"] = not case["b4_check"]
    selection["comparison_cases"] = selection["comparison_cases"][::-1]
    selection_path.write_text(json.dumps(selection), encoding="utf-8")

    cases = load_comparison_cases(tmp_path)
    assert tuple(case.case_id for case in cases) == _CASE_IDS[::-1]
    assert sum(case.in_standard_set for case in cases) == 10
    assert sum(case.in_b4_check for case in cases) == 3
    assert "smoke-near-power-panel-complete-evidence" in {
        case.case_id for case in cases if case.in_b4_check
    }

    selection["comparison_cases"][0]["scenario_id"] = "unlisted_case"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(RawSourceError, match="no checked source file"):
        load_comparison_cases(tmp_path)


def test_source_checks_accept_a_separate_case_list_and_require_the_campaign(tmp_path: Path) -> None:
    selection = json.loads((_REPO / SELECTED_SOURCES_PATH).read_bytes())
    profile_path = selection["profile"]["path"]
    profile = json.loads((_REPO / profile_path).read_bytes())
    case = profile["cases"][0]
    profile["cases"] = [case]
    for source in (profile["dt_file"], case["scenario_file"], case["sop_file"], case["baseline_sop_file"]):
        relative = source["path"]
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_REPO / relative).read_bytes())
    selections = [
        choice | {"standard": False, "b4_check": False}
        for choice in selection["comparison_cases"] if choice["scenario_id"] == case["scenario_id"]
    ]
    selection_path = tmp_path / SELECTED_SOURCES_PATH
    selection_path.parent.mkdir(parents=True)
    profile_file = tmp_path / profile_path

    def write_sources(purpose: SourceProfilePurpose, choices: list[dict[str, object]]) -> None:
        profile_file.write_text(json.dumps(profile | {"purpose": purpose}), encoding="utf-8")
        selection_path.write_text(json.dumps(selection | {
            "profile": {"path": profile_path, "sha256": sha256(profile_file.read_bytes()).hexdigest()},
            "comparison_cases": choices,
        }), encoding="utf-8")

    write_sources(RESEARCH_COMPARISON, selections)
    with pytest.raises(RawSourceError, match="missing or repeated cases"):
        load_comparison_cases(tmp_path)

    write_sources(SOURCE_CHECK, selections)
    cases = load_comparison_cases(tmp_path)
    assert len(cases) == len(selections)
    assert find_case_key(install_case_sources(tmp_path), cases[0].case_id) is not None
    with pytest.raises(ReviewInputError, match="Source checks do not use case answers"):
        load_reviewed_expected_results(
            tmp_path, review_source=SavedCaseReviewSource(tmp_path),
            review_ids=(), content_author_ids=frozenset(),
        )
    with pytest.raises(ValueError, match="Use the approved campaign path"):
        build_selected_b4_plans(tmp_path, observed_template(), frozenset({cases[0].case_id}))

    write_sources(SOURCE_CHECK, [*selections, selections[0]])
    with pytest.raises(RawSourceError, match="list each case once"):
        load_comparison_cases(tmp_path)

    write_sources(SOURCE_CHECK, [selections[0] | {"standard": True}, *selections[1:]])
    with pytest.raises(RawSourceError, match="Clear the research and B4 routing flags"):
        load_comparison_cases(tmp_path)
