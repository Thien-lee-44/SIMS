import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

from incident_platform.guidance.store import (
    GuidanceNote,
    GuidanceStore,
    GuideRequest,
    NoteFormat,
    Passage,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.tracing.run_logs import (
    LOG_CODE_CHECK_FAILED,
    LOG_CODE_PROVIDER_FAILED,
    LOG_CODE_SOURCE_MISSING,
    LOG_CODE_TIMEOUT,
    LOG_COMPLETED,
    LOG_EVENT_GUIDANCE_FAILED,
    LOG_EVENT_GUIDANCE_FULL,
    LOG_EVENT_GUIDANCE_READY,
    LOG_EVENT_GUIDANCE_SKIPPED,
    LOG_UNRESOLVED,
    log_run,
    write_run_log,
)


@dataclass(frozen=True)
class GuidanceChoice:
    passage: Passage
    note_format: NoteFormat


type ChooseGuidance = Callable[
    [GuideRequest, tuple[Passage, ...]], Awaitable[GuidanceChoice | None]
]


class GuidanceService:
    """Save an optional note after the original handoff is available."""

    def __init__(
        self, store: GuidanceStore, *, words: str, choose: ChooseGuidance | None = None,
        max_parallel: int = 2, total_seconds: float = 2.0, model_seconds: float = 0.5,
    ) -> None:
        if (
            not 1 <= len(words) <= 160 or not 1 <= max_parallel <= 8
            or not 0 < model_seconds < total_seconds <= 10
        ):
            raise ValueError("guidance settings exceed the allowed limits")
        self.store, self.words, self.choose = store, words, choose
        self.total_seconds, self.model_seconds = total_seconds, model_seconds
        self.max_parallel = max_parallel
        self._active = 0
        self._model_calls = 0

    def _take_slot(self, request: GuideRequest) -> bool:
        # Count work before scheduling it so work cannot pile up in the event loop.
        if self._active >= self.max_parallel:
            with log_run(run_id=request.run_id, incident_id=request.incident_id, trace_id=request.trace_id):
                write_run_log(LOG_EVENT_GUIDANCE_FULL, result=LOG_UNRESOLVED)
            return False
        self._active += 1
        return True

    def _finish(
        self, request: GuideRequest, tasks: set[asyncio.Task[None]], task: asyncio.Task[None],
    ) -> None:
        tasks.discard(task)
        self._active -= 1
        if not task.cancelled() and task.exception() is not None:
            with log_run(run_id=request.run_id, incident_id=request.incident_id, trace_id=request.trace_id):
                write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_CHECK_FAILED, result=LOG_UNRESOLVED)

    def start(self, request: GuideRequest, tasks: set[asyncio.Task[None]]) -> None:
        if self._take_slot(request):
            task = asyncio.create_task(self._run(request), name="add_approved_guidance")
            tasks.add(task)
            task.add_done_callback(partial(self._finish, request, tasks))

    async def add(self, request: GuideRequest) -> None:
        if self._take_slot(request):
            try:
                await self._run(request)
            finally:
                self._active -= 1

    async def _run(self, request: GuideRequest) -> None:
        with log_run(run_id=request.run_id, incident_id=request.incident_id, trace_id=request.trace_id):
            try:
                async with asyncio.timeout(self.total_seconds):
                    await self._add(request)
            except TimeoutError:
                write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_TIMEOUT, result=LOG_UNRESOLVED)
            except (OSError, PersistenceError, ValueError):
                write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_CHECK_FAILED, result=LOG_UNRESOLVED)

    async def _add(self, request: GuideRequest) -> None:
        start = time.perf_counter()
        basis = await self.store.get_basis(request)
        if basis is None or not basis[1]:
            write_run_log(LOG_EVENT_GUIDANCE_SKIPPED)
            return
        state_hash, needs = basis
        if not await self.store.reserve(request, state_hash):
            write_run_log(LOG_EVENT_GUIDANCE_SKIPPED)
            return

        passages = await self.store.find(request, state_hash, needs, self.words)
        if passages:
            passages = await self.store.refresh(request, state_hash, needs, passages)
        if not passages:
            await self.store.mark_unavailable(request, state_hash)
            write_run_log(LOG_EVENT_GUIDANCE_SKIPPED, code=LOG_CODE_SOURCE_MISSING)
            return
        choice = None
        calls = 0
        if self.choose is not None and self._model_calls < max(1, self.max_parallel - 1):
            calls = 1
            self._model_calls += 1
            try:
                async with asyncio.timeout(self.model_seconds):
                    choice = await self.choose(request, passages)
            except TimeoutError:
                write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_TIMEOUT, call_count=calls)
            except (OSError, ValueError):
                write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_PROVIDER_FAILED, call_count=calls)
            finally:
                self._model_calls -= 1
        if choice is None or choice.passage not in passages:
            choice = GuidanceChoice(passages[0], "check_with_staff")
        note = GuidanceNote(choice.passage, choice.note_format)
        if await self.store.save(request, state_hash, needs, note):
            write_run_log(
                LOG_EVENT_GUIDANCE_READY, result=LOG_COMPLETED, item_count=len(passages), call_count=calls,
                duration_ms=int((time.perf_counter() - start) * 1000),
            )
        else:
            await self.store.mark_unavailable(request, state_hash)
            write_run_log(LOG_EVENT_GUIDANCE_FAILED, code=LOG_CODE_SOURCE_MISSING, result=LOG_UNRESOLVED)
