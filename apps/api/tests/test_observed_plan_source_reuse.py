"""Source inventory reuse stays local to one validation, never a runtime owner."""

from pathlib import Path

import pytest
from observed_native_fixtures import ROOT, observed_template

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_source_binding import Dev30SourceBinding, DtMode
from incident_platform.experiments.observed_native_records import exact
from incident_platform.experiments.source_tool_profile import SourceToolProfileV2


@pytest.mark.parametrize("raw", ("null", "[]", "1", '"template"'))
def test_loaders_reject_non_object_json(raw: str, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="must be a JSON object"):
        planner.load_observed_template(raw)
    (tmp_path / "dt-on").mkdir()
    (tmp_path / "dt-on" / "plan.json").write_text(raw)
    with pytest.raises(TypeError, match="must be a JSON object"):
        planner.read_observed_plans(tmp_path)


def test_case_source_reuse_preserves_cells_and_rechecks_each_invocation(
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
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda root: (case,))
    original_bind = planner.bind_dev30_sources
    original_profile = planner.dev30_source_profile
    bindings: list[tuple[str, DtMode]] = []
    profiles: list[tuple[str, DtMode]] = []

    def bind(root: Path, case_id: str, condition: DtMode) -> Dev30SourceBinding:
        bindings.append((case_id, condition))
        return original_bind(root, case_id, condition)

    def profile(binding: Dev30SourceBinding) -> SourceToolProfileV2:
        profiles.append((binding.case_id, binding.dt_mode))
        return original_profile(binding)

    monkeypatch.setattr(planner, "bind_dev30_sources", bind)
    monkeypatch.setattr(planner, "dev30_source_profile", profile)
    plans = planner.build_observed_plans(ROOT, template)
    assert [len(plan.configs) for plan in plans] == [8, 8]
    assert bindings == profiles == [(case.case_id, mode) for mode in ("on", "off")] * 2
    before = tuple(exact(plan) for plan in plans)

    planner.validate_observed_plans(ROOT, plans)
    assert bindings == profiles == [(case.case_id, mode) for mode in ("on", "off")] * 3
    assert tuple(exact(plan) for plan in plans) == before

    def unavailable(root: Path, case_id: str, condition: DtMode) -> Dev30SourceBinding:
        raise ValueError("independent original source is no longer available")

    monkeypatch.setattr(planner, "bind_dev30_sources", unavailable)
    with pytest.raises(ValueError, match="independent original source"):
        planner.validate_observed_plans(ROOT, plans)
