"""DEV30 planning progress reflects completed work without changing plans."""

from pathlib import Path

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.observed_native_records import exact


def test_plan_progress_reports_completed_units_and_preserves_frozen_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    template = observed_template()
    expected = planner.build_observed_plans(ROOT, template)
    phases: dict[str, list[tuple[int, int]]] = {}

    def report(phase: str, completed: int, total: int) -> None:
        phases.setdefault(phase, []).append((completed, total))

    actual = planner.build_observed_plans(ROOT, template, progress=report)
    assert tuple(exact(plan) for plan in actual) == tuple(exact(plan) for plan in expected)

    for condition, plan in zip(planner.CONDITIONS, actual, strict=True):
        directory = tmp_path / ("dt-" + condition)
        directory.mkdir()
        (directory / "plan.json").write_bytes(exact(plan))
    assert planner.read_observed_plans(tmp_path, progress=report) == expected

    assert {
        phase: (ticks[0], ticks[-1]) for phase, ticks in phases.items()
    } == {
        "catalog": ((0, 1), (1, 1)),
        "freeze": ((0, 8), (8, 8)),
        "validate-batches": ((0, 2), (2, 2)),
        "validate": ((0, 8), (8, 8)),
        "pair": ((0, 4), (4, 4)),
        "read": ((0, 2), (2, 2)),
    }
    for ticks in phases.values():
        completed = [count for count, _ in ticks]
        assert completed == sorted(set(completed))
        assert len(ticks) > 2 or ticks[-1][0] == 1
