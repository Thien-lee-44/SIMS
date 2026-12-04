"""Check that the standard case list limits the runs selected from the full plan."""

from argparse import Namespace
from collections import Counter
from types import SimpleNamespace
from typing import cast

from workflow_plan_setup import ROOT

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.experiments.commands.campaign import main
from incident_platform.experiments.commands.campaign_reports import (
    load_reviewed_answers,
    summarize_baselines,
)
from incident_platform.experiments.commands.campaign_setup import _requested_case_ids
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.runs.run_selected_cases import select_run_cells
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.scenario.model import BASE_REPORTS


def test_standard_cases_count_selected_runs_without_answer_reviews() -> None:
    catalog = load_comparison_cases(ROOT)
    selected = [case for case in catalog if case.in_standard_set]
    selected_ids = frozenset(case.case_id for case in selected)
    assert _requested_case_ids(Namespace(repo=ROOT, standard_cases=True)) == selected_ids
    assert len(catalog) == 30
    assert len(selected) == 10 and len({case.scenario_id for case in selected}) == 8
    assert Counter(case.family for case in selected) == {"fire_smoke": 5, "equipment_utility": 5}
    assert Counter(case.evidence_variant for case in selected) == {
        BASE_REPORTS: 4, "missing": 3, "conflicting": 3,
    }
    answer = load_reviewed_answers(ROOT)
    assert answer is None

    for condition in ("on", "off"):
        plan = cast(ObservedNativePlan, SimpleNamespace(configs=tuple(
            SimpleNamespace(
                config_id=f"{condition}-{index}-{baseline}", configuration=baseline,
                repetition_index=1, scenario=case.scenario,
            )
            for index, case in enumerate(catalog) for baseline in (B1, B2, B3, B4)
        )))
        assert len(plan.configs) == 120
        assert len(select_run_cells(plan)) == 90
        scheduled = select_run_cells(plan, selected_ids)
        assert [(cell.scenario.scenario_instance_id, cell.configuration) for cell in scheduled] == [
            (case.case_id, baseline) for case in selected for baseline in (B1, B2, B3)
        ]
        summary = summarize_baselines(plan, case_ids=selected_ids, reviewed_answers=answer)
        assert [row["planned_cells"] for row in summary] == [10, 10, 10]
        assert [row["missing_cells"] for row in summary] == [10, 10, 10]
        assert not any(row["decision_type_score"]["reviewed_answers_available"] for row in summary)

    assert main(["status", "--standard-cases"]) == 2
