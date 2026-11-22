"""Deadline diagnostics use original owning asyncio clocks, not wall durations."""
import asyncio
import json

import pytest

from incident_platform.output.observed_deadline_diagnostics import (
    deadline_remaining_ms, observe_verifier_budgets, verifier_budget,
)


async def test_independent_verifier_budget_clocks_report_owned_remaining(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert deadline_remaining_ms(None) is None
    started = asyncio.timeout(0.01)
    with observe_verifier_budgets(), pytest.raises(TimeoutError):
        async with started:
            verifier_budget("assessor_supervisor_armed", remaining_ms=deadline_remaining_ms(started))
            await asyncio.Event().wait()
    with observe_verifier_budgets():
        verifier_budget("assessor_supervisor_exited", deadline_expired=started.expired(),
                        remaining_ms=deadline_remaining_ms(started))
    rows = [json.loads(line.message.removeprefix("verifier_budget ")) for line in caplog.records]
    assert 0 <= rows[0]["remaining_ms"] <= 10
    assert rows[1] == {"event": "assessor_supervisor_exited", "deadline_expired": True, "remaining_ms": 0}
