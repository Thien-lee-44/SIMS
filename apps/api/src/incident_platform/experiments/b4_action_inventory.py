"""Read-only B4 action evidence from original owned journals (#98 / #128).

These are in-process views, not a trace_record, export_manifest, or permission
to publish an empirical B3/B4 comparison. Routing decisions and terminal owner
results remain in their native append-only journals.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.experiments.b4_route_trace import inspect_b4_route_trace
from incident_platform.persistence.adaptive_measurement import AdaptiveWorkflowAudit
from incident_platform.persistence.adaptive_records import AdaptiveHistory, RouteAdmitted
from incident_platform.persistence.role_tool_history import (
    ToolEpisodeHistory,
    call_capture_complete,
)
from incident_platform.persistence.role_tool_records import (
    SourceToolObserved,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
)
from incident_platform.tracing.inference import _observation
from incident_platform.tracing.model import (
    FinishedEvent,
    LlmOperation,
    StartedEvent,
    TraceRecordV7,
)

TraceEvent = StartedEvent | FinishedEvent


@dataclass(frozen=True)
class B4OriginalActionCapture:
    """Unmodified action events retained by one source owner."""

    origin: Literal["child_inference", "child_source_tool", "verifier"]
    decision_id: str | None
    child_execution_id: str | None
    trace_id: str
    events: tuple[TraceEvent, ...]


@dataclass(frozen=True)
class B4OriginalActionInventory:
    """Original trace fragments, never a synthesized parent trace or archive."""

    run_id: str
    incident_id: str
    parent_trace_id: str
    decision_ids: tuple[str, ...]
    captures: tuple[B4OriginalActionCapture, ...]
    source_tool_reservations: int
    source_tool_observations: int
    missing_child_histories: tuple[str, ...]
    empty_captures: tuple[str, ...]
    routing_trace_status: Literal["journal_only", "original_lifecycle_captured"]
    terminal_trace_status: Literal["owner_result_only", "not_terminal"]
    pending_owner_reservations: tuple[str, ...] = ()

    @property
    def captured_event_count(self) -> int:
        return sum(len(capture.events) for capture in self.captures)

    @property
    def capture_coverage(self) -> "B4OriginalActionCoverage":
        """Only original started/finished pairs count as captured actions."""
        return inspect_b4_capture_coverage(self)


@dataclass(frozen=True)
class B4OriginalActionCoverage:
    """Read-only coverage status; never grants trace or terminal authority."""

    started_actions: int
    finished_actions: int
    unfinished_actions: tuple[tuple[str, str], ...]
    routing_trace_status: Literal["journal_only", "original_lifecycle_captured"]
    terminal_trace_status: Literal["owner_result_only", "not_terminal"]
    missing_child_histories: tuple[str, ...]
    empty_captures: tuple[str, ...]
    pending_owner_reservations: tuple[str, ...]
    status: Literal["complete", "partial"]


def inspect_b4_capture_coverage(
    inventory: B4OriginalActionInventory,
) -> B4OriginalActionCoverage:
    """Count actual original capture pairs without manufacturing absent events.

    The capture is an action-scoped owner observation, not an arbitrary slice
    of a shared trace: a finish must follow its start in that same capture.
    Retry/failed calls can retain unfinished starts; they are explicitly
    partial instead of silently counted as finished.
    """
    started: set[tuple[str, str]] = set()
    finished: set[tuple[str, str]] = set()
    for capture in inventory.captures:
        local_started: dict[str, StartedEvent] = {}
        local_finished: set[str] = set()
        for event in capture.events:
            if (
                event.run_id != inventory.run_id
                or event.incident_id != inventory.incident_id
                or event.trace_id != capture.trace_id
            ):
                raise ValueError("B4 captured action differs from its original run or trace")
            identity = (capture.trace_id, event.action_id)
            if isinstance(event, StartedEvent):
                if event.action_id in local_started or identity in started:
                    raise ValueError("B4 original action start is duplicated")
                local_started[event.action_id] = event
                started.add(identity)
            else:
                first = local_started.get(event.action_id)
                if first is None or event.action_id in local_finished or identity in finished:
                    raise ValueError("B4 original action finish has no unique start")
                if (
                    event.run_id != first.run_id
                    or event.trace_id != first.trace_id
                    or event.incident_id != first.incident_id
                    or event.config_id != first.config_id
                    or event.actor != first.actor
                    or event.basis != first.basis
                    or event.details.operation != first.details.operation
                    or event.parent_action_id != first.parent_action_id
                    or event.retry_of_action_id != first.retry_of_action_id
                    or event.sequence <= first.sequence
                ):
                    raise ValueError("B4 original action finish differs from its start")
                local_finished.add(event.action_id)
                finished.add(identity)
    unfinished = tuple(sorted(started - finished))
    complete = (
        not unfinished
        and not inventory.missing_child_histories
        and not inventory.empty_captures
        and not inventory.pending_owner_reservations
        and inventory.routing_trace_status == "original_lifecycle_captured"
        and inventory.terminal_trace_status == "not_terminal"
    )
    return B4OriginalActionCoverage(
        started_actions=len(started),
        finished_actions=len(finished),
        unfinished_actions=unfinished,
        routing_trace_status=inventory.routing_trace_status,
        terminal_trace_status=inventory.terminal_trace_status,
        missing_child_histories=inventory.missing_child_histories,
        empty_captures=inventory.empty_captures,
        pending_owner_reservations=inventory.pending_owner_reservations,
        status="complete" if complete else "partial",
    )


def _pending_child_owner_reservations(child: ToolEpisodeHistory) -> tuple[str, ...]:
    """Use the exact replayed owner tail, not absence of trace events alone."""
    child_id = child.execution.execution_id
    pending: list[str] = []
    if child.reservation is not None and child.result is None:
        pending.append(
            f"child_inference:{child_id}:{child.reservation.request.call_id}"
        )
    if child.tool_reserved is not None and child.tool_observed is None:
        pending.append(
            f"child_source_tool:{child_id}:{child.tool_reserved.command_id}"
        )
    return tuple(pending)


def _check_observed_child_inference(
    reserved: ToolCallReserved | None, observed: ToolCallObserved,
) -> None:
    """A finished original action must report its actual owner inference outcome.

    Failed role executions may stop after ToolCallObserved rather than reaching
    response consumption, so the completed-response replay gate alone is not
    sufficient to validate their retained finish/status/result.
    """
    if not any(isinstance(event, FinishedEvent) for event in observed.events):
        return
    if (
        reserved is None
        or len(observed.events) != 2
        or not isinstance(observed.events[0], StartedEvent)
        or not isinstance(observed.events[1], FinishedEvent)
    ):
        raise ValueError("B4 original inference capture differs from its reserved call")
    start, finish = observed.events
    assert isinstance(start, StartedEvent) and isinstance(finish, FinishedEvent)
    operation = start.details.operation
    if isinstance(operation, LlmOperation):
        expected = _observation(
            observed.result, reserved.request, operation.request,
        )
        if (
            finish.details.status != expected.status
            or finish.details.result != expected.result
            or finish.details.diagnostics != expected.diagnostics
        ):
            raise ValueError("B4 captured inference finish differs from original owner result")
        if not call_capture_complete(reserved, observed):
            raise ValueError("B4 original inference capture differs from its reserved call")
        return
    raise ValueError("B4 original inference capture differs from its reserved call")


def inspect_b4_original_actions(
    history: AdaptiveHistory,
    children: tuple[ToolEpisodeHistory, ...],
    audit: AdaptiveWorkflowAudit,
    parent_trace: TraceRecordV7 | None = None,
) -> B4OriginalActionInventory:
    """Join exact child/verification trace fragments to already verified B4 audit.

    The bridge obtains each child through its original owner, while the workflow
    audit verifies the parent's replay, role IDs, child profile hashes and terminal
    command identity. This join cannot authorize new owner actions or claim full
    routing/terminal trace coverage from native journal records.
    """
    basis = history.execution.initial_basis
    if (
        audit.run_id != basis.run_id
        or audit.incident_id != basis.incident_id
        or audit.trace_id != history.execution.trace_id
        or audit.routing.execution_id != history.execution.execution_id
    ):
        raise ValueError("B4 action inventory differs from original owner identity")
    child_by_id = {child.execution.execution_id: child for child in children}
    if len(child_by_id) != len(children):
        raise ValueError("duplicate B4 child execution in action inventory")

    captures: list[B4OriginalActionCapture] = []
    missing: list[str] = []
    empty: list[str] = []
    pending: list[str] = []
    event_ids: set[tuple[str, str]] = set()
    tool_reservations = tool_observations = 0

    def append_capture(
        origin: Literal["child_inference", "child_source_tool", "verifier"],
        decision_id: str | None,
        child_id: str | None,
        trace_id: str,
        events: tuple[TraceEvent, ...],
    ) -> None:
        if not events:
            empty.append(f"{origin}:{child_id or 'parent'}:{decision_id or 'verifier'}")
        for event in events:
            if (
                event.run_id != basis.run_id
                or event.incident_id != basis.incident_id
                or event.trace_id != trace_id
            ):
                raise ValueError("B4 action event differs from original owner scope")
            identity = (trace_id, event.event_id)
            if identity in event_ids:
                raise ValueError("B4 action event occurs in more than one owner capture")
            event_ids.add(identity)
        captures.append(
            B4OriginalActionCapture(
                origin=origin,
                decision_id=decision_id,
                child_execution_id=child_id,
                trace_id=trace_id,
                events=events,
            )
        )

    selected = {
        route.child_execution_id: route.decision_id
        for row in history.events
        if isinstance((route := row.observation), RouteAdmitted)
        and route.child_execution_id is not None
    }
    if set(child_by_id) - set(selected):
        raise ValueError("B4 action child was not admitted by original route")
    if tuple(selected.values()) != tuple(
        episode.decision_id for episode in audit.routing.episodes
    ):
        raise ValueError("B4 action route inventory differs from audited child order")

    for child_id, decision_id in selected.items():
        child = child_by_id.get(child_id)
        if child is None:
            missing.append(child_id)
            continue
        # The replayed owner tail retains reservations with no observed trace.
        pending.extend(_pending_child_owner_reservations(child))
        reserved_call: ToolCallReserved | None = None
        for row in child.events:
            observed = row.observation
            if isinstance(observed, ToolCallReserved):
                reserved_call = observed
            if isinstance(observed, SourceToolReserved):
                tool_reservations += 1
            elif isinstance(observed, ToolCallObserved):
                _check_observed_child_inference(reserved_call, observed)
                append_capture(
                    "child_inference", decision_id, child_id,
                    child.execution.trace_id, observed.events,
                )
            elif isinstance(observed, SourceToolObserved):
                tool_observations += 1
                append_capture(
                    "child_source_tool", decision_id, child_id,
                    child.execution.trace_id, observed.events,
                )

    if history.verification_result is not None:
        append_capture(
            "verifier", None, None, history.execution.trace_id,
            history.verification_result.events,
        )
    elif history.verification_started or history.verification_request is not None:
        empty.append("verifier:parent:pending")

    route_coverage = (
        inspect_b4_route_trace(history, parent_trace)
        if parent_trace is not None else None
    )
    inventory = B4OriginalActionInventory(
        run_id=basis.run_id,
        incident_id=basis.incident_id,
        parent_trace_id=history.execution.trace_id,
        decision_ids=tuple(decision.decision_id for decision in audit.routing.decisions),
        captures=tuple(captures),
        source_tool_reservations=tool_reservations,
        source_tool_observations=tool_observations,
        missing_child_histories=tuple(missing),
        empty_captures=tuple(empty),
        pending_owner_reservations=tuple(pending),
        routing_trace_status=(
            "original_lifecycle_captured"
            if route_coverage is not None and route_coverage.status == "captured"
            else "journal_only"
        ),
        terminal_trace_status=(
            "owner_result_only" if audit.terminal.lane is not None else "not_terminal"
        ),
    )
    # Reject forged pairs even when each event ID and owner scope is individually valid.
    inspect_b4_capture_coverage(inventory)
    return inventory
