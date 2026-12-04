"""Check that the plan covers each case and checks its sources."""

import io
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from workflow_plan_setup import observed_plan_pair

from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.evaluation.case_review_cli import main, write_matrix
from incident_platform.experiments.inputs.case_matrix import campaign_matrix

_REPO = Path(__file__).resolve().parents[5]


def test_full_matrix_keeps_four_baselines_and_two_independent_dt_conditions() -> None:
    matrix = campaign_matrix(_REPO, model_key="model-a", repetitions=(1,))
    assert len(matrix.cells) == 240
    for condition in ("on", "off"):
        for baseline in (B1, B2, B3, B4):
            cells = [cell for cell in matrix.cells
                     if cell.condition == condition and cell.configuration == baseline]
            assert len(cells) == 30
            assert Counter(cell.case.family for cell in cells) == {
                "fire_smoke": 15, "equipment_utility": 15,
            }
            assert Counter(cell.case.evidence_variant for cell in cells) == {
                name: 5 for name in (BASE_REPORTS, "delayed", "duplicate", "stale_irrelevant",
                                     "missing", "conflicting")
            }
            assert {cell.repetition_index for cell in cells} == {1}
    assert {cell.key for cell in matrix.cells if cell.condition == "on"} == {
        cell.key for cell in matrix.cells if cell.condition == "off"
    }


def test_repetitions_and_model_label_do_not_change_selected_cases() -> None:
    first = campaign_matrix(_REPO, model_key="model-a", repetitions=(1,))
    second = campaign_matrix(_REPO, model_key="model-b", repetitions=(1, 3))
    assert len(second.cells) == 480
    assert first.cases == second.cases
    assert {cell.repetition_index for cell in second.cells} == {1, 3}
    stream = io.StringIO()
    write_matrix(second, stream)
    assert len(stream.getvalue().splitlines()) == 482
    assert stream.getvalue().splitlines()[0] == "# Planned comparison runs"


@pytest.mark.parametrize("repetitions", ((), (0,), (-1,), (1, 1), (True,)))
def test_invalid_repetition_schedule_is_rejected(repetitions: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="repetition"):
        campaign_matrix(_REPO, model_key="model-a", repetitions=repetitions)


def test_preflight_checks_both_conditions_without_starting_a_run(monkeypatch, capsys) -> None:
    from incident_platform.evaluation import case_review_cli

    plans = observed_plan_pair()
    monkeypatch.setattr(case_review_cli, "read_observed_plans", lambda _: plans)
    main([
        "preflight", "--repo", str(_REPO), "--model-key", "sample-model",
        "--repetition", "1", "--native-plans", "comparison",
    ])
    report = json.loads(capsys.readouterr().out)
    assert report["planned_original_cells"] == 240
    assert report["runtime_admission"] is None
    assert {row["condition"] for row in report["conditions"]} == {"on", "off"}


def test_cli_keeps_the_existing_check_report(monkeypatch, capsys, tmp_path: Path) -> None:
    original = tmp_path / "original.tsv"
    original.write_text("original", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["check-runs", "plan", "--repo", str(_REPO),
                                     "--model-key", "model-a", "--repetition", "1",
                                     "--output", str(original)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"
    assert original.read_text(encoding="utf-8") == "original"


def test_cli_rejects_malformed_native_plan_without_echoing_content(
    monkeypatch, capsys, tmp_path: Path,
) -> None:
    plans = tmp_path / "plans"
    (plans / "dt-on").mkdir(parents=True)
    (plans / "dt-on" / "common-plan.json").write_text(
        '{"sensitive-input-marker": 1, "sensitive-input-marker": 2}', encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["check-runs", "preflight", "--repo", str(_REPO),
                                     "--model-key", "model-a", "--repetition", "1",
                                     "--native-plans", str(plans)])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    stdout = capsys.readouterr().out
    assert json.loads(stdout)["status"] == "rejected"
    assert "sensitive-input-marker" not in stdout
