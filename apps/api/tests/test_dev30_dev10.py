"""DEV10 limits final-only scheduling without changing the original DEV30 matrix."""

from collections import Counter
from types import SimpleNamespace
from typing import cast

from observed_native_fixtures import ROOT

from incident_platform.experiments.dev30_catalog import DEV10_CASE_IDS, load_dev30_catalog
from incident_platform.experiments.dev30_cli import _b1_b3_summary, _reviewed_gold, main
from incident_platform.experiments.dev30_final_only import selected_final_cells
from incident_platform.experiments.observed_native_records import ObservedNativePlan


def test_dev10_keeps_gold_and_only_counts_the_shared_selected_b1_b3_cells() -> None:
    catalog = load_dev30_catalog(ROOT)
    selected = [case for case in catalog if case.case_id in DEV10_CASE_IDS]
    assert len(catalog) == 30
    assert len(selected) == 10 and len({case.scenario_id for case in selected}) == 8
    assert Counter(case.family for case in selected) == {"fire_smoke": 5, "equipment_utility": 5}
    assert Counter(case.evidence_variant for case in selected) == {
        "clean": 4, "missing": 3, "conflicting": 3,
    }
    gold = _reviewed_gold(ROOT)
    assert gold is not None
    assert all((case.case_id, case.scenario_version) in gold.cases for case in selected)

    for condition in ("on", "off"):
        plan = cast(ObservedNativePlan, SimpleNamespace(configs=tuple(
            SimpleNamespace(
                config_id=f"{condition}-{index}-{baseline}", configuration=baseline,
                repetition_index=1, scenario=case.scenario,
            )
            for index, case in enumerate(catalog) for baseline in ("B1", "B2", "B3", "B4")
        )))
        assert len(plan.configs) == 120
        assert len(selected_final_cells(plan)) == 90
        scheduled = selected_final_cells(plan, DEV10_CASE_IDS)
        assert [(cell.scenario.scenario_instance_id, cell.configuration) for cell in scheduled] == [
            (case.case_id, baseline) for case in selected for baseline in ("B1", "B2", "B3")
        ]
        summary = _b1_b3_summary(plan, case_ids=DEV10_CASE_IDS, gold=gold)
        assert [row["planned_cells"] for row in summary] == [10, 10, 10]
        assert [row["missing_cells"] for row in summary] == [10, 10, 10]

    assert main(["status", "--dev10"]) == 2
