"""Planning progress reports completed work and leaves the plan intact."""

from pathlib import Path

import pytest
from workflow_plan_setup import ROOT, observed_template

from incident_platform.common.json_bytes import write_model_json
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_CONDITIONS


def test_plan_progress_reports_counts_without_changing_saved_plan_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    template = observed_template()
    expected = planner.build_observed_plans(ROOT, template)
    phases: dict[str, list[tuple[int, int]]] = {}

    def report(phase: str, completed: int, total: int) -> None:
        phases.setdefault(phase, []).append((completed, total))

    actual = planner.build_observed_plans(ROOT, template, progress=report)
    assert tuple(write_model_json(plan) for plan in actual) == tuple(write_model_json(plan) for plan in expected)

    for condition, plan in zip(DIGITAL_TWIN_CONDITIONS, actual, strict=True):
        directory = tmp_path / ("dt-" + condition)
        directory.mkdir()
        (directory / "plan.json").write_bytes(write_model_json(plan))
    assert planner.read_observed_plans(tmp_path, progress=report) == expected

    assert {
        phase: (ticks[0], ticks[-1]) for phase, ticks in phases.items()
    } == {
        "catalog": ((0, 1), (1, 1)),
        "build_case_settings": ((0, 8), (8, 8)),
        "validate-batches": ((0, 2), (2, 2)),
        "validate": ((0, 8), (8, 8)),
        "pair": ((0, 4), (4, 4)),
        "read": ((0, 2), (2, 2)),
    }
    for ticks in phases.values():
        completed = [count for count, _ in ticks]
        assert completed == sorted(set(completed))
        assert len(ticks) > 2 or ticks[-1][0] == 1
