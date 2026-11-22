"""Baseline jobs retain exact paired cell identities without modifying the default."""

from types import SimpleNamespace
from typing import cast

import pytest

from incident_platform.experiments import dev30_cli
from incident_platform.experiments.dev30_final_only import selected_final_cells
from incident_platform.experiments.observed_native_plan import ObservedNativePlan


def test_baseline_cli_scope_paired_frozen_cells() -> None:
    parse = dev30_cli.parser().parse_args
    select = dev30_cli._requested_final_baseline_ids
    assert select(parse(["run", "--final-only"])) is None
    chosen = select(parse(["run", "--final-only", "--baseline", "B2", "--dev10"]))
    assert chosen == frozenset({"B2"})
    with pytest.raises(dev30_cli.SetupError, match="BASELINE_SCOPE_DUPLICATE"):
        select(parse(["run", "--final-only", "--baseline", "B2", "--baseline", "B2"]))
    with pytest.raises(dev30_cli.SetupError, match="BASELINE_SCOPE_REQUIRES_FINAL_ONLY"):
        select(parse(["run", "--baseline", "B3"]))
    for condition in ("on", "off"):
        configs = tuple(SimpleNamespace(
            scenario=SimpleNamespace(scenario_instance_id=case), repetition_index=1,
            configuration=baseline, dt_condition=condition,
            config_id=f"{condition}-{case}-{baseline}",
        ) for case in ("first", "second") for baseline in ("B1", "B2", "B3", "B4"))
        plan = cast(ObservedNativePlan, SimpleNamespace(configs=configs))
        assert len(selected_final_cells(plan)) == 6
        assert [c.config_id for c in selected_final_cells(plan, baseline_ids=chosen)] == [
            f"{condition}-first-B2", f"{condition}-second-B2",
        ]
        assert [c.config_id for c in selected_final_cells(
            plan, frozenset({"second"}), baseline_ids=chosen,
        )] == [f"{condition}-second-B2"]
        incomplete = cast(ObservedNativePlan, SimpleNamespace(
            configs=tuple(c for c in configs if c.config_id != f"{condition}-second-B2"),
        ))
        with pytest.raises(ValueError, match="complete frozen"):
            selected_final_cells(incomplete, baseline_ids=chosen)
