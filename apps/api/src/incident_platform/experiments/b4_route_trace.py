"""Join actual native B4 routing lifecycles to original committed decisions.

Never construct StartedEvent/FinishedEvent from a journal. Only genuine
TraceSession events count; a legacy journal-only archive remains explicitly
missing, not silently reported as a complete action trace.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.persistence.adaptive_records import AdaptiveHistory, RouteAdmitted
from incident_platform.tracing.model import (
    ComponentActor,
    FinishedEvent,
    RoutingOperation,
    RoutingResult,
    StartedEvent,
    StateBasis,
    TraceRecordV7,
)


@dataclass(frozen=True)
class B4RouteTraceCoverage:
    status: Literal["captured", "partial", "journal_only"]
    committed_decision_ids: tuple[str, ...]
    traced_decision_ids: tuple[str, ...]
    missing_decision_ids: tuple[str, ...]
    failed_action_ids: tuple[str, ...]


def _expected_route_result(route: RouteAdmitted) -> tuple[str, str]:
    kind = (
        "retrieve" if route.action == "a3"
        else "replan" if route.reason == "replan_needed"
        else "terminal_candidate" if route.action in ("a6", "a7")
        else "invoke_role"
    )
    reason = (
        "policy_limit" if route.reason.endswith("limit")
        else "uncertainty" if route.reason == "unknown"
        else "conflict" if route.reason == "unchecked_conflict"
        else "missing_information" if route.reason == "retrieval_needed"
        else "verification_needed" if route.reason == "verification_needed"
        else "policy_terminal"
    )
    return kind, reason


def inspect_b4_route_trace(
    history: AdaptiveHistory, parent_trace: TraceRecordV7
) -> B4RouteTraceCoverage:
    """Reject forged/foreign actual trace actions, identify original missing ones."""
    trace = TraceRecordV7.model_validate(parent_trace)
    execution = history.execution
    if (
        trace.run_id != execution.initial_basis.run_id
        or trace.incident_id != execution.initial_basis.incident_id
        or trace.trace_id != execution.trace_id
    ):
        raise ValueError("original B4 routing trace belongs to another execution")

    routes = tuple(
        event.observation
        for event in history.events
        if isinstance(event.observation, RouteAdmitted)
    )
    by_id = {route.decision_id: route for route in routes}
    if len(by_id) != len(routes):
        raise ValueError("original B4 journal repeated a decision identity")

    starts: dict[str, StartedEvent] = {}
    finishes: dict[str, FinishedEvent] = {}
    for event in trace.events:
        if not isinstance(event.details.operation, RoutingOperation):
            continue
        if isinstance(event, StartedEvent):
            if event.action_id in starts:
                raise ValueError("duplicate original B4 routing start")
            starts[event.action_id] = event
        else:
            if event.action_id in finishes:
                raise ValueError("duplicate original B4 routing finish")
            finishes[event.action_id] = event

    policy = execution.profile.policy
    succeeded: set[str] = set()
    failed: list[str] = []
    for action_id, start in starts.items():
        op = start.details.operation
        assert isinstance(op, RoutingOperation)
        if (
            op.policy_id != policy.policy_id
            or op.policy_version != policy.policy_version
            or start.actor != ComponentActor(kind="component", component_id="adaptive-router")
        ):
            raise ValueError("actual B4 router actor or policy differs from frozen owner")
        finish = finishes.get(action_id)
        if finish is None:
            raise ValueError("original B4 route trace has an unfinished action")
        if finish.details.status != "succeeded":
            # The deterministic decision_id can be retried after a real failed
            # attempt. Only a separately finished *successful* action proves
            # an admitted route; retain prior failure observations intact.
            failed.append(action_id)
            continue
        route = by_id.get(op.decision_id)
        if route is None or op.decision_id in succeeded:
            raise ValueError("successful B4 trace has no unique committed route")
        expected, reason = _expected_route_result(route)
        result = finish.details.result
        if (
            start.basis != StateBasis(kind="incident_state", state=route.before)
            or not isinstance(result, RoutingResult)
            or result.decision != expected
            or result.reason_codes != (reason,)
            or result.related_action_ids
        ):
            raise ValueError("actual B4 routing trace differs from committed decision")
        succeeded.add(route.decision_id)

    if set(finishes) - set(starts):
        raise ValueError("original B4 routing finish lacks its start")
    committed = tuple(by_id)
    captured = tuple(decision_id for decision_id in committed if decision_id in succeeded)
    missing = tuple(decision_id for decision_id in committed if decision_id not in succeeded)
    return B4RouteTraceCoverage(
        status=(
            "captured" if not missing
            else "journal_only" if not captured
            else "partial"
        ),
        committed_decision_ids=committed,
        traced_decision_ids=captured,
        missing_decision_ids=missing,
        failed_action_ids=tuple(failed),
    )
