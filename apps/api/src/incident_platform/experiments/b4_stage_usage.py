"""Read-only per-stage B4 metrics from exact original child and verifier owners.

This is an engineering #98/#128 view. It does not create new measured runs,
rewrite v6/v7 artifacts, count routing admissions as source-tool calls,
or substitute historical journal entries for real terminal trace actions.
"""

from dataclasses import dataclass
from typing import Literal

from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowObservation
from incident_platform.experiments.b4_common_usage import inspect_b4_common_usage
from incident_platform.experiments.records import CostMeasurement, RunUsage
from incident_platform.inference.model import Measurement
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_records import (
    SourceToolObserved,
    SourceToolReserved,
)


@dataclass(frozen=True)
class B4StageUsage:
    origin: Literal["child", "verifier"]
    decision_id: str | None
    child_execution_id: str | None
    role_id: str
    outcome: str | None
    usage: RunUsage


@dataclass(frozen=True)
class B4StageUsageInventory:
    run_id: str
    parent_trace_id: str
    stages: tuple[B4StageUsage, ...]
    observed_run_usage: RunUsage
    publication_status: Literal["engineering_only"] = "engineering_only"


def _measurement(value: int | None, reason: str) -> Measurement:
    return (
        Measurement.unavailable(reason)
        if value is None else Measurement.reported(value)
    )


def _tool_calls(history: ToolEpisodeHistory | None) -> Measurement:
    """Count observed original source-tool attempts only when fully settled."""
    if history is None:
        return Measurement.unavailable("child-history-not-supplied")
    events = history.events
    reserved = sum(isinstance(row.observation, SourceToolReserved) for row in events)
    observed = sum(isinstance(row.observation, SourceToolObserved) for row in events)
    if reserved != observed:
        return Measurement.unavailable("source-tool-reservation-pending")
    return Measurement.reported(observed)


def inspect_b4_stage_usage(
    observed: B4OwnedWorkflowObservation,
) -> B4StageUsageInventory:
    """Project exact per-child/per-verifier metrics, preserving null + reason."""
    common = inspect_b4_common_usage(observed)
    audit = observed.audit.routing
    history = observed.result.snapshot.history
    children = {
        child.execution.execution_id: child for child in observed.child_histories
    }
    if len(children) != len(observed.child_histories):
        raise ValueError("duplicate original B4 child history")
    stages: list[B4StageUsage] = []
    counted_source_attempts = 0

    for episode in audit.episodes:
        child = children.get(episode.child_execution_id)
        if episode.child_history_available != (child is not None):
            raise ValueError("original B4 stage availability differs from owner audit")
        tools = _tool_calls(child)
        if tools.value is not None:
            counted_source_attempts += tools.value
        stages.append(B4StageUsage(
            origin="child",
            decision_id=episode.decision_id,
            child_execution_id=episode.child_execution_id,
            role_id=episode.role_id,
            outcome=episode.outcome,
            usage=RunUsage(
                agent_calls=_measurement(
                    episode.agent_calls, "child-agent-reservations-unavailable"
                ),
                llm_calls=_measurement(
                    episode.provider_calls, "child-provider-calls-unavailable"
                ),
                tool_calls=tools,
                retrieval_calls=_measurement(
                    episode.handler_calls, "child-handler-calls-unavailable"
                ),
                input_tokens=episode.input_tokens,
                output_tokens=episode.output_tokens,
                provider_latency_ms=episode.provider_latency_ms,
                provider_cost=episode.provider_cost,
            ),
        ))

    if not observed.action_inventory.missing_child_histories:
        # A count can be reconciled only if every source-tool reservation has
        # a retained observation, not if its measured result is still pending.
        stage_tools = tuple(stage.usage.tool_calls for stage in stages)
        if (all(item.value is not None for item in stage_tools)
            and counted_source_attempts != observed.action_inventory.source_tool_observations):
            raise ValueError("original B4 stage tools differ from action inventory")

    verifier = history.verification_result
    if verifier is not None:
        result = verifier.result
        llm_calls = observed.observed_usage.verifier_calls
        input_tokens = result.usage.input_tokens
        output_tokens = result.usage.output_tokens
        latency = result.usage.provider_latency_ms
        outcome = "completed"
    elif history.verification_started or history.verification_request is not None:
        pending = "verifier-observation-pending"
        llm_calls = input_tokens = output_tokens = latency = Measurement.unavailable(pending)
        outcome = "pending"
    else:
        llm_calls = input_tokens = output_tokens = latency = Measurement.reported(0)
        outcome = "not_started"

    stages.append(B4StageUsage(
        origin="verifier",
        decision_id=None,
        child_execution_id=None,
        role_id="verification",
        outcome=outcome,
        usage=RunUsage(
            agent_calls=Measurement.reported(
                int(history.verification_request is not None)
            ),
            llm_calls=llm_calls,
            tool_calls=Measurement.reported(0),
            retrieval_calls=Measurement.reported(0),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider_latency_ms=latency,
            provider_cost=CostMeasurement.unavailable(
                "the inference port reports no provider cost"
            ),
        ),
    ))
    return B4StageUsageInventory(
        run_id=common.run_id,
        parent_trace_id=common.parent_trace_id,
        stages=tuple(stages),
        observed_run_usage=common.usage,
    )
