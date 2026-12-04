"""Reserve each run before sending it and save the result before retrying."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.run_records import FailureClass, RetryPolicy


@dataclass(frozen=True)
class AttemptCell:
    config_id: str
    retry: RetryPolicy


@dataclass(frozen=True)
class AttemptObservation:
    config_id: str
    run_id: str
    failure_class: FailureClass | None


def _needs_attempt(chain: list[AttemptObservation], retry: RetryPolicy) -> bool:
    return not chain or (
        chain[-1].failure_class in retry.retry_on and len(chain) < retry.max_attempts
    )


def matrix_is_finished(
    cells: tuple[AttemptCell, ...], observations: tuple[AttemptObservation, ...],
) -> bool:
    chains: dict[str, list[AttemptObservation]] = {}
    for observation in observations:
        chains.setdefault(observation.config_id, []).append(observation)
    return all(not _needs_attempt(chains.get(cell.config_id, []), cell.retry) for cell in cells)


async def run_reserved_matrix(
    cells: tuple[AttemptCell, ...], *,
    observations: Callable[[], tuple[AttemptObservation, ...]],
    new_id: Callable[[], str],
    commit: Callable[[ReservedAttempt | None], Awaitable[None]],
    execute: Callable[[ReservedAttempt], Awaitable[None]],
    can_finalize: Callable[[ReservedAttempt], bool],
) -> None:
    """Save the plan before dispatch. The adapter checks sources and recovery.

    The caller has already restored its exact saved plan and rejected unresolved
    reservations. This helper neither promotes imported observations nor retries
    a publication whose outcome is unknown.
    """
    for cell in cells:
        while True:
            chain = [item for item in observations() if item.config_id == cell.config_id]
            if not _needs_attempt(chain, cell.retry):
                break
            reservation = ReservedAttempt(
                run_id=new_id(), trace_id=new_id(), config_id=cell.config_id,
                retry_of_run_id=chain[-1].run_id if chain else None, usage=_unknown_usage(),
            )
            await commit(reservation)
            before = len(observations())
            try:
                await execute(reservation)
            except (Exception, asyncio.CancelledError) as original:
                recorded = observations()
                if (len(recorded) == before + 1
                    and (recorded[-1].run_id, recorded[-1].config_id) == (reservation.run_id, reservation.config_id)):
                    try:
                        settled = can_finalize(reservation)
                    # Keep the reservation if the check fails and report the run error.
                    except (Exception, asyncio.CancelledError) as settlement_error:  # noqa: BLE001
                        original.add_note(f"attempt settlement check failed: {type(settlement_error).__name__}")
                        settled = False
                    try:
                        if settled:
                            await commit(None)
                    # Report the run error even if saving its checkpoint fails.
                    except (Exception, asyncio.CancelledError) as checkpoint_error:  # noqa: BLE001
                        original.add_note(f"checkpoint publication failed: {type(checkpoint_error).__name__}")
                raise
            await commit(None)
