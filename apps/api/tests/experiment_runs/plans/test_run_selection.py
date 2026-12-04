"""Check how the runner selects complete groups of cases."""

from types import SimpleNamespace
from typing import cast

import pytest

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.experiments.commands import campaign as campaign_cli
from incident_platform.experiments.commands import campaign_setup
from incident_platform.experiments.inputs.build_plan import ObservedNativePlan
from incident_platform.experiments.runs.run_selected_cases import select_run_cells


def test_final_run_selection_filters_cases_and_modes_and_requires_complete_pairs() -> None:
    parse = campaign_cli.parser().parse_args
    select = campaign_setup._requested_baselines
    assert select(parse(["run"])) is None
    chosen = select(parse(["run", "--baseline", B2, "--standard-cases"]))
    assert parse(["run", "--standard-cases"]).standard_cases
    assert chosen == frozenset({B2})
    with pytest.raises(campaign_setup.CampaignSetupError, match="BASELINE_SCOPE_DUPLICATE"):
        select(parse(["run", "--baseline", B2, "--baseline", B2]))
    assert select(parse(["run", "--baseline", B3])) == frozenset({B3})
    with pytest.raises(campaign_setup.CampaignSetupError, match="BASELINE_SCOPE_REQUIRES_RUN"):
        select(parse(["status", "--baseline", B3]))
    for condition in ("on", "off"):
        configs = tuple(SimpleNamespace(
            scenario=SimpleNamespace(scenario_instance_id=case), repetition_index=1,
            configuration=baseline, dt_condition=condition,
            config_id=f"{condition}-{case}-{baseline}",
        ) for case in ("first", "second") for baseline in (B1, B2, B3, B4))
        plan = cast(ObservedNativePlan, SimpleNamespace(configs=configs))
        assert len(select_run_cells(plan)) == 6
        assert [c.config_id for c in select_run_cells(plan, baseline_ids=chosen)] == [
            f"{condition}-first-B2", f"{condition}-second-B2",
        ]
        assert [c.config_id for c in select_run_cells(
            plan, frozenset({"second"}), baseline_ids=chosen,
        )] == [f"{condition}-second-B2"]
        incomplete = cast(ObservedNativePlan, SimpleNamespace(
            configs=tuple(c for c in configs if c.config_id != f"{condition}-second-B2"),
        ))
        with pytest.raises(ValueError, match="include every selected case and baseline"):
            select_run_cells(incomplete, baseline_ids=chosen)
