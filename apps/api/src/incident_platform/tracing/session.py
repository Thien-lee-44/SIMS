"""Keep a run's trace events in memory within its event and size limits."""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock

from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.contracts.timestamps import normalize_timestamp
from incident_platform.tracing._checked import checked_model
from incident_platform.tracing.errors import (
    TRACE_ACTION_LIFECYCLE_INVALID,
    TRACE_CLOCK_INVALID,
    TRACE_SCHEMA_UNKNOWN,
    TraceValidationError,
)
from incident_platform.tracing.model import (
    BasicRunTrace,
    CampaignTrace,
    FinishedEvent,
    FiveRoleTrace,
    FixedRoleTrace,
    ModelBenchmarkTrace,
    RawAndStateTrace,
    SourceToolTrace,
    StartedEvent,
    _TraceRecord,
)
from incident_platform.tracing.validation import LifecycleIndex

_TRACE_TYPES = (
    BasicRunTrace, RawAndStateTrace, FiveRoleTrace, SourceToolTrace,
    ModelBenchmarkTrace, CampaignTrace, FixedRoleTrace,
)


@dataclass(frozen=True, slots=True)
class ActionHandle:
    """Identify a trace session. Callers check permission when they run an action."""

    action_id: str


class TraceSession:
    def __init__(
        self,
        template: BasicRunTrace | RawAndStateTrace | FiveRoleTrace | SourceToolTrace | ModelBenchmarkTrace | CampaignTrace | FixedRoleTrace,
        *,
        new_id: Callable[[], str],
        clock: Callable[[], datetime],
        monotonic: Callable[[], float],
    ) -> None:
        record_type = type(template)
        if record_type not in _TRACE_TYPES:
            raise TraceValidationError(TRACE_SCHEMA_UNKNOWN, ("schema_id",))
        self._record_type = record_type
        self._template = self._record_type.model_validate(template)
        if self._template.events or self._template.trace_status != "open":
            raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
        self._index = LifecycleIndex(self._template)
        self._events: list[StartedEvent | FinishedEvent] = []
        self._open_actions: dict[str, tuple[ActionHandle, float]] = {}
        self._lock = Lock()
        self._new_id, self._clock, self._monotonic = new_id, clock, monotonic
        self._last_monotonic: float | None = None
        self._sealed = False

    def restore_completed_prefix(self, events: tuple[StartedEvent | FinishedEvent, ...]) -> None:
        """Restore observer state only; events never grant execution/source authority.

        The application must supply the original history from an independent store. Unfinished actions
        cannot acquire a new runtime handle or monotonic start clock through restoration.
        """
        with self._exclusive():
            if self._events or self._open_actions or self._sealed:
                raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
            restored: list[StartedEvent | FinishedEvent] = []
            index = LifecycleIndex(self._template)
            for event in events:
                checked = (checked_model(StartedEvent, event) if isinstance(event, StartedEvent)
                           else checked_model(FinishedEvent, event))
                index.append(checked)
                restored.append(checked)
            index.check_sealed()
            self._index, self._events = index, restored

    @property
    def context_ids(self) -> tuple[str, str, str]:
        return self._template.run_id, self._template.trace_id, self._template.incident_id

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        # No waiting on event-loop callbacks or reentrant caller-supplied sources.
        if not self._lock.acquire(blocking=False):
            raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
        try:
            yield
        finally:
            self._lock.release()

    def _read_clocks(self) -> tuple[str, float]:
        try:
            moment, tick = self._clock(), self._monotonic()
            if (
                not isinstance(moment, datetime)
                or moment.tzinfo is None
                or moment.utcoffset() is None
                or type(tick) not in (int, float)
                or not math.isfinite(tick)
                or (self._last_monotonic is not None and tick < self._last_monotonic)
            ):
                raise TraceValidationError(TRACE_CLOCK_INVALID)
            text = normalize_timestamp(moment.astimezone(UTC).isoformat())
        except TraceValidationError:
            raise
        except Exception:  # noqa: BLE001
            # Report a clock error if an installed clock fails. Leave out its error details.
            raise TraceValidationError(TRACE_CLOCK_INVALID) from None
        return text, tick

    def _next_unused_id(self, reserved_id: str | None = None) -> str:
        try:
            value = self._new_id()
        except Exception:  # noqa: BLE001
            # An installed ID maker can raise any error. Report a trace error code without its details.
            raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID) from None
        if (
            not isinstance(value, str)
            or value == reserved_id
            or value in self._index.seen_events
            or (value in self._index.starts)
        ):
            raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
        return value

    def begin(
        self,
        *,
        actor: object,
        basis: object,
        operation: object,
        source_links: tuple[object, ...] = (),
        parent_action_id: str | None = None,
        retry_of_action_id: str | None = None,
    ) -> ActionHandle:
        with self._exclusive():
            if self._sealed:
                raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
            action_id = self._next_unused_id()
            event_id = self._next_unused_id(action_id)
            recorded_at, tick = self._read_clocks()
            event = checked_model(
                StartedEvent,
                {
                    "phase": "started",
                    "event_id": event_id,
                    "sequence": len(self._events),
                    "run_id": self._template.run_id,
                    "trace_id": self._template.trace_id,
                    "incident_id": self._template.incident_id,
                    "config_id": self._template.config.config_id,
                    "action_id": action_id,
                    "parent_action_id": parent_action_id,
                    "retry_of_action_id": retry_of_action_id,
                    "actor": actor,
                    "basis": basis,
                    "recorded_at": recorded_at,
                    "details": {"operation": operation, "source_links": source_links},
                },
            )
            self._index.append(event)
            handle = ActionHandle(action_id)
            self._events.append(event)
            self._open_actions[action_id] = (handle, tick)
            self._last_monotonic = tick
            return handle

    def finish(
        self,
        handle: ActionHandle,
        *,
        status: str,
        result: object,
        issues: tuple[object, ...] = (),
        before_publish: Callable[[], None] | None = None,
    ) -> None:
        with self._exclusive():
            if type(handle) is not ActionHandle:
                raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
            started = self._open_actions.get(handle.action_id)
            if self._sealed or started is None or started[0] is not handle:
                raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)
            previous = self._index.starts[handle.action_id]
            recorded_at, tick = self._read_clocks()
            elapsed_ms = (tick - started[1]) * 1000
            if not math.isfinite(elapsed_ms) or not 0 <= elapsed_ms <= MAX_SAFE_INTEGER:
                raise TraceValidationError(TRACE_CLOCK_INVALID)
            document = previous.model_dump(mode="json", exclude={"details"})
            document.update(
                {
                    "phase": "finished",
                    "event_id": self._next_unused_id(),
                    "sequence": len(self._events),
                    "recorded_at": recorded_at,
                    "details": {
                        "operation": previous.details.operation,
                        "status": status,
                        "duration_ms": round(elapsed_ms),
                        "result": result,
                        "issues": issues,
                    },
                }
            )
            event = checked_model(FinishedEvent, document)
            # An optional application guard runs after injected clock/ID callbacks,
            # but before the event becomes observable. It must not reenter this session.
            if before_publish is not None:
                before_publish()
            self._index.append(event)
            self._events.append(event)
            del self._open_actions[handle.action_id]
            self._last_monotonic = tick

    def _build_trace(self, status: str) -> _TraceRecord:
        document = self._template.model_dump(mode="json", exclude={"events"})
        document.update({"trace_status": status, "events": tuple(self._events)})
        return self._record_type.model_validate(document)

    def read_trace(self) -> _TraceRecord:
        with self._exclusive():
            return self._build_trace("sealed" if self._sealed else "open")

    def seal(self) -> _TraceRecord:
        with self._exclusive():
            self._index.check_sealed()
            result = self._build_trace("sealed")
            self._sealed = True
            return result
