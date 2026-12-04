"""Deadline reports use the clock of the asyncio loop that set the deadline."""
import asyncio
import json
import logging

import pytest

from incident_platform.output.verifier_timing import (
    deadline_remaining_ms,
    observe_verifier_budgets,
    verifier_budget,
)


async def test_verifier_logs_debug_on_start_and_warning_on_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="incident_platform.output.verifier_timing")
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
    assert [line.levelno for line in caplog.records] == [logging.DEBUG, logging.WARNING]
