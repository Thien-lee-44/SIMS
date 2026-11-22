"""Shared real reservation progression, including interrupted publication."""

import asyncio
from itertools import count

import pytest

from incident_platform.experiments.attempt_matrix import (
    AttemptCell,
    AttemptObservation,
    run_reserved_matrix,
)
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import RetryPolicy


def cell() -> AttemptCell:
    return AttemptCell("config", RetryPolicy(policy_version="retry-r1", max_attempts=2,
                                             retry_on=("provider_error",)))


@pytest.mark.asyncio
async def test_retry_reserves_new_identity_and_retains_failed_denominator() -> None:
    records: list[AttemptObservation] = []
    events: list[ReservedAttempt | None] = []
    ids = count()

    async def commit(pending: ReservedAttempt | None) -> None:
        events.append(pending)

    async def execute(pending: ReservedAttempt) -> None:
        assert events[-1] is pending
        records.append(AttemptObservation(pending.config_id, pending.run_id,
                                          "provider_error" if len(records) == 0 else None))

    await run_reserved_matrix((cell(),), observations=lambda: tuple(records),
                              new_id=lambda: f"id-{next(ids)}", commit=commit, execute=execute, can_finalize=lambda pending: True)
    assert len(records) == 2
    assert len(events) == 4 and events[1] is None and events[3] is None
    first, second = events[0], events[2]
    assert first is not None and second is not None
    assert second.retry_of_run_id == first.run_id and second.run_id != first.run_id
    await run_reserved_matrix((cell(),), observations=lambda: tuple(records),
                              new_id=lambda: pytest.fail("completed matrix redispatched"), commit=commit, execute=execute, can_finalize=lambda pending: True)
    assert len(events) == 4


@pytest.mark.asyncio
async def test_unknown_reservation_never_dispatches() -> None:
    async def commit(pending: ReservedAttempt | None) -> None:
        raise RuntimeError("unknown acknowledgement")

    async def execute(pending: ReservedAttempt) -> None:
        pytest.fail("dispatch before committed reservation")

    with pytest.raises(RuntimeError, match="unknown acknowledgement"):
        await run_reserved_matrix((cell(),), observations=lambda: (), new_id=lambda: "id",
                                  commit=commit, execute=execute, can_finalize=lambda pending: True)


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("publication_fails", [False, True])
async def test_cancellation_preserves_original_and_only_publishes_actual_outcome(
    observed: bool, publication_fails: bool,
) -> None:
    records: list[AttemptObservation] = []
    events: list[ReservedAttempt | None] = []
    original = asyncio.CancelledError()

    async def commit(pending: ReservedAttempt | None) -> None:
        events.append(pending)
        if pending is None and publication_fails:
            raise RuntimeError("private failure detail")

    async def execute(pending: ReservedAttempt) -> None:
        if observed:
            records.append(AttemptObservation(pending.config_id, pending.run_id, "cancelled"))
        raise original

    with pytest.raises(asyncio.CancelledError) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
                                  commit=commit, execute=execute, can_finalize=lambda pending: True)
    assert caught.value is original
    assert len(events) == (2 if observed else 1)
    assert getattr(original, "__notes__", []) == (
        ["checkpoint publication failed: RuntimeError"] if observed and publication_fails else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", ["matching", "foreign-run", "foreign-config"])
@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_failure_finalization_requires_matching_observation_and_owner_settlement(
    identity: str, settled: bool, cancelled: bool,
) -> None:
    records: list[AttemptObservation] = []
    publications: list[ReservedAttempt | None] = []
    original = asyncio.CancelledError() if cancelled else RuntimeError("original failure")
    calls = 0

    async def commit(pending: ReservedAttempt | None) -> None:
        publications.append(pending)

    async def execute(pending: ReservedAttempt) -> None:
        nonlocal calls
        calls += 1
        records.append(AttemptObservation(
            "foreign" if identity == "foreign-config" else pending.config_id,
            "foreign" if identity == "foreign-run" else pending.run_id,
            "cancelled" if cancelled else "runner_error"))
        raise original

    with pytest.raises(type(original)) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
            commit=commit, execute=execute, can_finalize=lambda pending: settled)
    assert caught.value is original
    assert calls == 1
    assert len(publications) == (2 if identity == "matching" and settled else 1)
    assert publications[0] is not None
    assert not getattr(original, "__notes__", [])


@pytest.mark.parametrize("original_cancelled", [False, True])
@pytest.mark.parametrize("check_cancelled", [False, True])
async def test_failed_settlement_check_preserves_original_and_pending(
    original_cancelled: bool, check_cancelled: bool,
) -> None:
    original = asyncio.CancelledError() if original_cancelled else RuntimeError("original")
    check_error = asyncio.CancelledError() if check_cancelled else ValueError("private detail")
    records: list[AttemptObservation] = []
    publications: list[ReservedAttempt | None] = []

    async def commit(pending: ReservedAttempt | None) -> None:
        publications.append(pending)

    async def execute(pending: ReservedAttempt) -> None:
        records.append(AttemptObservation(pending.config_id, pending.run_id, "runner_error"))
        raise original

    def can_finalize(pending: ReservedAttempt) -> bool:
        raise check_error

    with pytest.raises(type(original)) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
            commit=commit, execute=execute, can_finalize=can_finalize)
    assert caught.value is original
    assert len(publications) == 1 and publications[0] is not None
    assert original.__notes__ == [f"attempt settlement check failed: {type(check_error).__name__}"]
