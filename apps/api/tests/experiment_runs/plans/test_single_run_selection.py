import asyncio
from types import SimpleNamespace

import pytest

from incident_platform.contracts.baselines import B3, B4
from incident_platform.experiments.commands import campaign as cli
from incident_platform.experiments.commands import campaign_setup
from incident_platform.experiments.runs import run_selected_cases as runner
from incident_platform.experiments.runs.selected_cases import run_in_order


@pytest.mark.asyncio
async def test_run_selection_reserves_only_the_requested_case(tmp_path, monkeypatch):
    def config(condition, case):
        return SimpleNamespace(configuration=B3, dt_condition=condition, repetition_index=1,
                               scenario=SimpleNamespace(scenario_instance_id=case, scenario_input_id="sample_reports"))

    arms = {arm: SimpleNamespace(plan=tuple(config(arm, case) for case in ("smoke_in_hall", "power_failure")),
                                check_recorded_attempt=lambda: None,
                                environment=SimpleNamespace(repository_root=tmp_path))
            for arm in ("on", "off")}
    monkeypatch.setattr(runner, "select_run_cells", lambda plan, *_args, **_kwargs: plan)
    monkeypatch.setattr(runner, "load_comparison_cases", lambda _root: ())
    seen = []

    class StopBeforeDispatch(Exception):
        pass

    def on_start(config, settled, total):
        seen.append((runner.case_run_key(config), settled, total))
        raise StopBeforeDispatch

    def arguments(*cells):
        result = []
        for part in cells:
            result += ["--cell", part]
        return cli.parser().parse_args(["run", *result])

    exact = campaign_setup._requested_exact_cells(arguments("B3:off:power_failure:1"))
    with pytest.raises(StopBeforeDispatch):
        await runner.run_selected_cases(installations=arms, on_result=lambda: None,
                                    on_cell_start=on_start, cell_ids=exact)
    assert seen == [((B3, "off", "power_failure", 1), 0, 1)]
    for invalid in ((B3, "wrong-arm", "power_failure", 1), (B3, "off", "unknown", 1)):
        with pytest.raises(ValueError, match="matches one planned run"):
            await runner.run_selected_cases(installations=arms, on_result=lambda: None,
                                        on_cell_start=on_start, cell_ids=frozenset({invalid}))
    assert len(seen) == 1
    with pytest.raises(campaign_setup.CampaignSetupError, match="EXACT_CELL_DUPLICATE"):
        campaign_setup._requested_exact_cells(arguments("B3:off:power_failure:1", "B3:off:power_failure:1"))


def test_b4_case_scope_uses_only_exact_case_names() -> None:
    arguments = cli.parser().parse_args([
        "run",
        "--cell", "B4:off:power_failure:1", "--cell", "B4:on:smoke_in_hall:1",
    ])

    scope = campaign_setup.read_case_selection(arguments)

    assert scope.b4_only
    assert scope.exact_cells == {(B4, "off", "power_failure", 1), (B4, "on", "smoke_in_hall", 1)}
    assert campaign_setup.b4_test_case_ids(scope) == {"smoke_in_hall", "power_failure"}
    assert scope.explicit and scope.baseline_ids == {B4}


@pytest.mark.parametrize("workers", [1, 2, 4])
async def test_case_results_follow_plan_when_workers_finish_out_of_order(workers: int) -> None:
    started = []
    finished = []
    saved = []
    others_finished = asyncio.Event()
    cases = tuple(range(workers + 1))
    if workers == 1:
        others_finished.set()

    async def run(case: int) -> int:
        started.append(case)
        if case == 0:
            await others_finished.wait()
        finished.append(case)
        if len(finished) == workers - 1:
            others_finished.set()
        return case

    async def save(case: int, result: int) -> None:
        if case == 0:
            assert started == list(cases[:workers])
        assert result == case
        saved.append(case)

    await asyncio.wait_for(
        run_in_order(cases, workers=workers, run=run, save=save, stop_after=lambda _: False),
        timeout=5,
    )

    assert started == saved == list(cases)
    assert finished.index(0) == workers - 1


async def test_slow_first_case_leaves_room_for_more_work() -> None:
    workers = 3
    cases = tuple(range(3 * workers))
    release_first = asyncio.Event()
    next_group_finished = asyncio.Event()
    started: list[int] = []
    saved: list[int] = []
    active = peak = 0

    async def run(case: int) -> int:
        nonlocal active, peak
        started.append(case)
        active += 1
        peak = max(peak, active)
        if case == 0:
            await release_first.wait()
        await asyncio.sleep(0)
        active -= 1
        if case == workers * 2 - 1:
            next_group_finished.set()
        return case

    async def save(case: int, value: int) -> None:
        assert case == value
        saved.append(case)

    task = asyncio.create_task(run_in_order(cases, workers=workers, run=run, save=save,
                                           stop_after=lambda _: False))
    try:
        await asyncio.wait_for(next_group_finished.wait(), timeout=5)
        assert started == list(cases[:2 * workers])
        assert saved == []
        assert peak == workers
    finally:
        release_first.set()
        await asyncio.wait_for(task, timeout=5)
    assert started == saved == list(cases)


@pytest.mark.parametrize("raise_error", [True, False], ids=["error", "unresolved"])
async def test_stopping_admission_keeps_other_started_case_results(raise_error: bool) -> None:
    first_started = asyncio.Event()
    stop_detected = asyncio.Event()
    started = []
    saved = []

    class CaseFailure(RuntimeError):
        pass

    async def run(case: int) -> bool:
        started.append(case)
        if case == 0:
            first_started.set()
            await stop_detected.wait()
            return False
        await first_started.wait()
        stop_detected.set()
        if raise_error:
            raise CaseFailure
        return True

    async def save(case: int, result: bool) -> None:
        saved.append((case, result))

    result = run_in_order([0, 1, 2, 3], workers=2, run=run, save=save,
                          stop_after=lambda result: result)
    if raise_error:
        with pytest.raises(CaseFailure):
            await asyncio.wait_for(result, timeout=5)
    else:
        await asyncio.wait_for(result, timeout=5)
    assert started == [0, 1]
    assert saved == ([(0, False)] if raise_error else [(0, False), (1, True)])


def test_selecting_b4_cases_does_not_change_the_run_settings() -> None:
    arguments = cli.parser().parse_args(["run", "--baseline", B4])
    assert campaign_setup.read_case_selection(arguments).b4_only
    assert not campaign_setup.uses_b4_test_settings(arguments)

    arguments = cli.parser().parse_args(["run", "--baseline", B4, "--case-id", "smoke_in_hall"])
    scope = campaign_setup.read_case_selection(arguments)
    assert scope.b4_only and scope.case_ids == {"smoke_in_hall"}
    assert not campaign_setup.uses_b4_test_settings(arguments)

    arguments = cli.parser().parse_args(["run", "--baseline", B3, "--baseline", B4])
    assert campaign_setup.read_case_selection(arguments).baseline_ids == {B3, B4}
    assert not campaign_setup.uses_b4_test_settings(arguments)

    arguments = cli.parser().parse_args([
        "run", "--cell", "B4:off:smoke_in_hall:1", "--b4-test-data", "routing_cases.json",
    ])
    assert campaign_setup.read_case_selection(arguments).b4_only
    assert campaign_setup.uses_b4_test_settings(arguments)
