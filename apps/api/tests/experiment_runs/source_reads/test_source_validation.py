"""Reuse the source list only within one validation."""

from pathlib import Path

import pytest
from workflow_plan_setup import ROOT, observed_template

from incident_platform.common.json_bytes import write_model_json
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.digital_twin_conditions import DigitalTwinCondition
from incident_platform.experiments.sources.case_sources import CaseSources
from incident_platform.tools.source_settings import SourceToolSettings


@pytest.mark.parametrize("raw", ("null", "[]", "1", '"template"'))
def test_loaders_reject_non_object_json(raw: str, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="must be a JSON object"):
        planner.load_observed_template(raw)
    (tmp_path / "dt-on").mkdir()
    (tmp_path / "dt-on" / "plan.json").write_text(raw)
    with pytest.raises(TypeError, match="must be a JSON object"):
        planner.read_observed_plans(tmp_path)


def test_case_source_reuse_keeps_cells_and_rechecks_each_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A single real case keeps this regression narrow; the full matrix/paired
    # source parity tests independently cover all thirty pinned cases.
    template = observed_template()
    repetition = template.repetitions[0]
    template = template.model_copy(update={"repetitions": (
        repetition,
        planner.ObservedRepetition(repetition_index=2, randomness=repetition.randomness),
    )})
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda root: (case,))
    original_bind = planner.load_case_sources
    original_profile = planner.build_case_read_settings
    bindings: list[tuple[str, DigitalTwinCondition]] = []
    profiles: list[tuple[str, DigitalTwinCondition]] = []

    def bind(root: Path, case_id: str, condition: DigitalTwinCondition) -> CaseSources:
        bindings.append((case_id, condition))
        return original_bind(root, case_id, condition)

    def profile(binding: CaseSources) -> SourceToolSettings:
        profiles.append((binding.case_id, binding.dt_mode))
        return original_profile(binding)

    monkeypatch.setattr(planner, "load_case_sources", bind)
    monkeypatch.setattr(planner, "build_case_read_settings", profile)
    plans = planner.build_observed_plans(ROOT, template)
    assert [len(plan.configs) for plan in plans] == [8, 8]
    assert bindings == profiles == [(case.case_id, mode) for mode in ("on", "off")] * 2
    before = tuple(write_model_json(plan) for plan in plans)

    planner.validate_observed_plans(ROOT, plans)
    assert bindings == profiles == [(case.case_id, mode) for mode in ("on", "off")] * 3
    assert tuple(write_model_json(plan) for plan in plans) == before

    def unavailable(root: Path, case_id: str, condition: DigitalTwinCondition) -> CaseSources:
        raise ValueError("independent original source is no longer available")

    monkeypatch.setattr(planner, "load_case_sources", unavailable)
    with pytest.raises(ValueError, match="independent original source"):
        planner.validate_observed_plans(ROOT, plans)
