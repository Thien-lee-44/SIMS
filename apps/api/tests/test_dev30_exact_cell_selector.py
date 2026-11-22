from types import SimpleNamespace

import pytest

from incident_platform.experiments import dev30_cli as cli
from incident_platform.experiments import dev30_final_only as runner


@pytest.mark.asyncio
async def test_only_exact_requested_fresh_cell_reaches_reservation(tmp_path, monkeypatch):
    def config(condition, case):
        return SimpleNamespace(configuration="B3", dt_condition=condition, repetition_index=1,
                               scenario=SimpleNamespace(scenario_instance_id=case, scenario_version="r1"))

    arms = {arm: SimpleNamespace(plan=tuple(config(arm, case) for case in ("case-a", "case-b")),
                                verify_live_artifacts=lambda: None,
                                environment=SimpleNamespace(repository_root=tmp_path))
            for arm in ("on", "off")}
    monkeypatch.setattr(runner, "selected_final_cells", lambda plan, *_args, **_kwargs: plan)
    monkeypatch.setattr(runner, "load_dev30_catalog", lambda _root: ())
    seen = []

    class StopBeforeDispatch(Exception):
        pass

    def on_start(config, settled, total):
        seen.append((runner.final_cell_key(config), settled, total))
        raise StopBeforeDispatch

    def arguments(*cells):
        result = []
        for part in cells:
            result += ["--cell", part]
        return cli.parser().parse_args(["run", "--final-only", *result])

    exact = cli._requested_exact_cells(arguments("B3:off:case-b:1"))
    with pytest.raises(StopBeforeDispatch):
        await runner.run_final_only(installations=arms, on_final=lambda: None,
                                    on_cell_start=on_start, cell_ids=exact)
    assert seen == [(("B3", "off", "case-b", 1), 0, 1)]
    for invalid in (("B3", "wrong-arm", "case-b", 1), ("B3", "off", "unknown", 1)):
        with pytest.raises(ValueError, match="unknown or ambiguous"):
            await runner.run_final_only(installations=arms, on_final=lambda: None,
                                        on_cell_start=on_start, cell_ids=frozenset({invalid}))
    assert len(seen) == 1
    with pytest.raises(cli.SetupError, match="EXACT_CELL_DUPLICATE"):
        cli._requested_exact_cells(arguments("B3:off:case-b:1", "B3:off:case-b:1"))
