"""In-process common RunUsage projection of original owned B4 observations.

Not a run_record, benchmark producer, reportable comparison or persisted schema.
The existing #96 RunUsage interpretation is retained; original routing admissions
are separate from source-tool handler counts.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowObservation
from incident_platform.experiments.records import RunUsage
from incident_platform.inference.model import Measurement


@dataclass(frozen=True)
class B4CommonUsageObservation:
    run_id: str
    incident_id: str
    parent_trace_id: str
    workflow_disposition: str
    usage: RunUsage
    routing_retrieval_admissions: int
    routing_replan_admissions: int
    publication_status: Literal["engineering_only"]


def inspect_b4_common_usage(
    observed: B4OwnedWorkflowObservation,
) -> B4CommonUsageObservation:
    """Map original B4 facts to the same in-process usage categories as #96.

    Agent calls are reserved inference requests, not just provider invocations.
    Tool calls count observed source-tool attempts; if a reservation lacks an
    outcome, or a child owner is unavailable, its count remains unavailable.
    The separate B4 retrieval/replan admission counters are not tool calls.
    """
    if observed.parity.status != "shared_resources_equal":
        raise ValueError("B4 common usage requires genuine B3 role resource parity")
    history = observed.result.snapshot.history
    audit = observed.audit
    actions = observed.action_inventory
    totals = observed.observed_usage
    if (
        audit.run_id != actions.run_id
        or audit.incident_id != actions.incident_id
        or audit.trace_id != actions.parent_trace_id
    ):
        raise ValueError("B4 common usage differs from original action inventory")

    child_requests = tuple(episode.agent_calls for episode in audit.routing.episodes)
    if any(count is None for count in child_requests):
        agent_calls = Measurement.unavailable("one-or-more-original-children-unavailable")
    else:
        agent_calls = Measurement.reported(
            sum(count for count in child_requests if count is not None)
            + int(history.verification_request is not None)
        )
    if (
        actions.missing_child_histories
        or actions.source_tool_reservations != actions.source_tool_observations
    ):
        tool_calls = Measurement.unavailable("one-or-more-original-tool-results-unavailable")
    else:
        tool_calls = Measurement.reported(actions.source_tool_observations)

    return B4CommonUsageObservation(
        run_id=audit.run_id,
        incident_id=audit.incident_id,
        parent_trace_id=audit.trace_id,
        workflow_disposition=audit.workflow_disposition,
        usage=RunUsage(
            agent_calls=agent_calls,
            llm_calls=totals.provider_calls,
            tool_calls=tool_calls,
            retrieval_calls=totals.handler_calls,
            input_tokens=totals.input_tokens,
            output_tokens=totals.output_tokens,
            provider_latency_ms=totals.provider_latency_ms,
            provider_cost=totals.provider_cost,
        ),
        routing_retrieval_admissions=audit.routing.retrieval_admissions,
        routing_replan_admissions=audit.routing.replan_admissions,
        publication_status="engineering_only",
    )
