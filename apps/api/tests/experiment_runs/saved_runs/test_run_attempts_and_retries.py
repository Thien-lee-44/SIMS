"""Shared real reservation progression, including interrupted publication."""

import asyncio
from itertools import count

import pytest

from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.attempt_schedule import (
    AttemptCell,
    AttemptObservation,
    matrix_is_finished,
    run_reserved_matrix,
)
from incident_platform.experiments.storage.run_records import (
    RUN_CANCELLED,
    RUN_FAILURE_CANCELLED,
    RetryPolicy,
)


def cell() -> AttemptCell:
    return AttemptCell("config", RetryPolicy(policy_version="retry_provider_error", max_attempts=2,
                                             retry_on=("provider_error",)))


@pytest.mark.asyncio
async def test_retry_gets_a_new_id_and_keeps_failed_attempts_in_the_count() -> None:
    records: list[AttemptObservation] = []
    events: list[ReservedAttempt | None] = []
    may_publish_final: list[bool] = []
    ids = count()

    async def commit(reservation: ReservedAttempt | None) -> None:
        events.append(reservation)
        may_publish_final.append(reservation is None and matrix_is_finished((cell(),), tuple(records)))

    async def execute(reservation: ReservedAttempt) -> None:
        assert events[-1] is reservation
        records.append(AttemptObservation(reservation.config_id, reservation.run_id,
                                          "provider_error" if len(records) == 0 else None))

    await run_reserved_matrix((cell(),), observations=lambda: tuple(records),
                              new_id=lambda: f"id-{next(ids)}", commit=commit, execute=execute, can_finalize=lambda reservation: True)
    assert len(records) == 2
    assert len(events) == 4 and events[1] is None and events[3] is None
    assert may_publish_final == [False, False, False, True]
    first, second = events[0], events[2]
    assert first is not None and second is not None
    assert second.retry_of_run_id == first.run_id and second.run_id != first.run_id
    await run_reserved_matrix((cell(),), observations=lambda: tuple(records),
                              new_id=lambda: pytest.fail("completed matrix redispatched"), commit=commit, execute=execute, can_finalize=lambda reservation: True)
    assert len(events) == 4


@pytest.mark.asyncio
async def test_unknown_reservation_never_dispatches() -> None:
    async def commit(reservation: ReservedAttempt | None) -> None:
        raise RuntimeError("unknown acknowledgement")

    async def execute(reservation: ReservedAttempt) -> None:
        pytest.fail("dispatch before committed reservation")

    with pytest.raises(RuntimeError, match="unknown acknowledgement"):
        await run_reserved_matrix((cell(),), observations=lambda: (), new_id=lambda: "id",
                                  commit=commit, execute=execute, can_finalize=lambda reservation: True)


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("publication_fails", [False, True])
async def test_cancellation_keeps_original_and_only_publishes_actual_outcome(
    observed: bool, publication_fails: bool,
) -> None:
    records: list[AttemptObservation] = []
    events: list[ReservedAttempt | None] = []
    original = asyncio.CancelledError()

    async def commit(reservation: ReservedAttempt | None) -> None:
        events.append(reservation)
        if reservation is None and publication_fails:
            raise RuntimeError("private failure detail")

    async def execute(reservation: ReservedAttempt) -> None:
        if observed:
            records.append(AttemptObservation(reservation.config_id, reservation.run_id, RUN_CANCELLED))
        raise original

    with pytest.raises(asyncio.CancelledError) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
                                  commit=commit, execute=execute, can_finalize=lambda reservation: True)
    assert caught.value is original
    assert len(events) == (2 if observed else 1)
    assert getattr(original, "__notes__", []) == (
        ["checkpoint publication failed: RuntimeError"] if observed and publication_fails else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", ["matching", "foreign-run", "foreign-config"])
@pytest.mark.parametrize("settled", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_failed_attempt_requires_matching_observation_and_settled_source_records(
    identity: str, settled: bool, cancelled: bool,
) -> None:
    records: list[AttemptObservation] = []
    publications: list[ReservedAttempt | None] = []
    original = asyncio.CancelledError() if cancelled else RuntimeError("original failure")
    calls = 0

    async def commit(reservation: ReservedAttempt | None) -> None:
        publications.append(reservation)

    async def execute(reservation: ReservedAttempt) -> None:
        nonlocal calls
        calls += 1
        records.append(AttemptObservation(
            "foreign" if identity == "foreign-config" else reservation.config_id,
            "foreign" if identity == "foreign-run" else reservation.run_id,
            RUN_FAILURE_CANCELLED if cancelled else "runner_error"))
        raise original

    with pytest.raises(type(original)) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
            commit=commit, execute=execute, can_finalize=lambda reservation: settled)
    assert caught.value is original
    assert calls == 1
    assert len(publications) == (2 if identity == "matching" and settled else 1)
    assert publications[0] is not None
    assert not getattr(original, "__notes__", [])


@pytest.mark.parametrize("original_cancelled", [False, True])
@pytest.mark.parametrize("check_cancelled", [False, True])
async def test_failed_commit_check_keeps_the_original_error_and_reservation(
    original_cancelled: bool, check_cancelled: bool,
) -> None:
    original = asyncio.CancelledError() if original_cancelled else RuntimeError("original")
    check_error = asyncio.CancelledError() if check_cancelled else ValueError("private detail")
    records: list[AttemptObservation] = []
    publications: list[ReservedAttempt | None] = []

    async def commit(reservation: ReservedAttempt | None) -> None:
        publications.append(reservation)

    async def execute(reservation: ReservedAttempt) -> None:
        records.append(AttemptObservation(reservation.config_id, reservation.run_id, "runner_error"))
        raise original

    def can_finalize(reservation: ReservedAttempt) -> bool:
        raise check_error

    with pytest.raises(type(original)) as caught:
        await run_reserved_matrix((cell(),), observations=lambda: tuple(records), new_id=lambda: "id",
            commit=commit, execute=execute, can_finalize=can_finalize)
    assert caught.value is original
    assert len(publications) == 1 and publications[0] is not None
    assert original.__notes__ == [f"attempt settlement check failed: {type(check_error).__name__}"]
