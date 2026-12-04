"""Limit how many cases can run ahead and save results in plan order."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

MAX_CASE_WORKERS = 4


@dataclass(frozen=True)
class _Finished[Result]:
    value: Result


async def run_in_order[Case, Result](
    cases: Sequence[Case], *, workers: int,
    run: Callable[[Case], Awaitable[Result]],
    save: Callable[[Case, Result], Awaitable[None]],
    stop_after: Callable[[Result], bool],
) -> None:
    if not 1 <= workers <= MAX_CASE_WORKERS:
        raise ValueError(f"case workers must be between 1 and {MAX_CASE_WORKERS}")

    async def start(case: Case) -> Result:
        return await run(case)

    running: dict[asyncio.Task[Result], int] = {}
    ready: dict[int, _Finished[Result] | Exception | asyncio.CancelledError] = {}
    first_error: Exception | asyncio.CancelledError | None = None
    next_start = next_save = 0
    stopping = False
    # Allow one extra group to finish while an earlier case is still running.
    unsaved_limit = workers * 2 if workers > 1 else 1
    try:
        while running or (not stopping and next_start < len(cases)):
            # Handle a settled error before admitting any more cases.
            if not any(task.done() for task in running):
                while (
                    not stopping and len(running) < workers
                    and next_start < min(len(cases), next_save + unsaved_limit)
                ):
                    running[asyncio.create_task(start(cases[next_start]))] = next_start
                    next_start += 1
            completed, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for task in completed:
                index = running.pop(task)
                try:
                    result = task.result()
                # Let the other cases finish before raising this error.
                except (Exception, asyncio.CancelledError) as error:  # noqa: BLE001
                    ready[index] = error
                    stopping = True
                else:
                    ready[index] = _Finished(result)
                    stopping = stopping or stop_after(result)
            while next_save in ready:
                item = ready.pop(next_save)
                if isinstance(item, _Finished):
                    try:
                        await save(cases[next_save], item.value)
                    # Save the other finished cases before raising this error.
                    except Exception as error:  # noqa: BLE001
                        stopping = True
                        if first_error is None:
                            first_error = error
                elif first_error is None:
                    first_error = item
                next_save += 1
        if first_error is not None:
            raise first_error
    finally:
        # An explicit caller cancellation still cancels active work. A settled
        # failure stops new work but lets existing requests settle above.
        if running:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
