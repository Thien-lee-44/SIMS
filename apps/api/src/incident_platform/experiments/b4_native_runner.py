"""Native B4 execution through the original ADR0047 workflow owner.

Entry point consumes canonical State already produced by the common scenario
ingestion boundary; does not introduce another State engine or agent scheduler.
The separately versioned B4 record never reinterprets a B3 attempt.
"""

from dataclasses import dataclass

from incident_platform.experiments.adaptive_bridge import (
    B4OwnedWorkflowBridge,
    B4OwnedWorkflowObservation,
)
from incident_platform.experiments.b4_common_usage import inspect_b4_common_usage
from incident_platform.experiments.b4_native_records import B4NativeConfigV7, B4NativeRunV7
from incident_platform.experiments.benchmark_config import FixedRoleConfigurationV6
from incident_platform.experiments.records import CostMeasurement, RunUsage
from incident_platform.inference.model import Measurement
from incident_platform.persistence.adaptive_records import RouteAdmitted
from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflowSnapshot
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.role_execution_records import exact_bytes
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.state.binding import StateBinding
from incident_platform.tracing.model import TraceRecordV7


@dataclass(frozen=True)
class B4NativeAttempt:
    """Original owner artifacts plus separately typed common B4 run identity."""

    record: B4NativeRunV7
    snapshot: OwnedAdaptiveWorkflowSnapshot | None
    observed: B4OwnedWorkflowObservation | None
    ingestion_trace: TraceRecordV7 | None = None
    parent_trace: TraceRecordV7 | None = None
    planned_scenario: ScenarioDefinition | None = None


def _require_b3_configuration(
    config: B4NativeConfigV7, message: str,
) -> FixedRoleConfigurationV6:
    declared = config.reference_b3.configuration_specific
    if isinstance(declared, FixedRoleConfigurationV6):
        return declared
    raise ValueError(message)


def _require_installation(
    config: B4NativeConfigV7, bridge: B4OwnedWorkflowBridge
) -> None:
    B4NativeConfigV7.model_validate(config)
    if bridge.preflight().status != "shared_resources_equal":
        raise ValueError("B4 run cannot use unequal B3 role resources")
    if exact_bytes(config.workflow_profile) != exact_bytes(bridge.effective_profile):
        raise ValueError("B4 run installation differs from frozen workflow profile")
    declared = _require_b3_configuration(config, "B4 requires an original B3 role profile")
    if bridge.b3_profile != declared.profile:
        raise ValueError("B4 run installed B3 role reference differs from config")


def unresolved_b4_usage() -> RunUsage:
    unavailable = Measurement.unavailable("owned-observation-unavailable")
    return RunUsage(
        agent_calls=unavailable,
        llm_calls=unavailable,
        tool_calls=unavailable,
        retrieval_calls=unavailable,
        input_tokens=unavailable,
        output_tokens=unavailable,
        provider_latency_ms=unavailable,
        provider_cost=CostMeasurement.unavailable("owned-observation-unavailable"),
    )


def _attempt(
    config: B4NativeConfigV7,
    snapshot: OwnedAdaptiveWorkflowSnapshot,
    observed: B4OwnedWorkflowObservation | None,
    retry_of_run_id: str | None,
) -> B4NativeAttempt:
    execution, history = snapshot.execution, snapshot.history
    if observed is not None:
        if observed.result.snapshot != snapshot:
            raise ValueError("B4 run observation differs from original owner snapshot")
        measurement = inspect_b4_common_usage(observed)
        terminal = observed.terminal_lineage
        state = None if terminal is None else terminal.terminal_state
        calls = measurement.usage
        retrievals = measurement.routing_retrieval_admissions
        replans = measurement.routing_replan_admissions
        captured = observed.action_inventory.captured_event_count
    else:
        # A concurrent/pending owner outcome is not equivalent to a failed model.
        state = None
        calls = unresolved_b4_usage()
        routes = (
            event.observation for event in history.events
            if isinstance(event.observation, RouteAdmitted)
        )
        retained = tuple(routes)
        retrievals = sum(route.action == "a3" and route.counter_receipt_id is not None for route in retained)
        replans = sum(route.action != "a3" and route.counter_receipt_id is not None for route in retained)
        captured = None
    return B4NativeAttempt(
        record=B4NativeRunV7(
            schema_id="run_record",
            schema_version="7.0.0",
            configuration="B4",
            config_id=config.config_id,
            config_hash=config.config_hash,
            run_id=execution.initial_basis.run_id,
            trace_id=execution.trace_id,
            incident_id=execution.initial_basis.incident_id,
            workflow_id=execution.execution_id,
            retry_of_run_id=retry_of_run_id,
            workflow_disposition=(
                "unresolved" if observed is None else observed.result.disposition
            ),
            original_basis=execution.initial_basis,
            final_active_basis=history.basis,
            terminal_state=state,
            usage=calls,
            routing_retrieval_admissions=retrievals,
            routing_replan_admissions=replans,
            action_event_count=captured,
            original_journal_hash=history.last_hash,
        ),
        snapshot=snapshot,
        observed=observed,
    )


async def run_b4_native_attempt(
    config: B4NativeConfigV7,
    bridge: B4OwnedWorkflowBridge,
    *,
    workflow_id: str,
    run_id: str,
    incident_id: str,
    trace_id: str,
    source_receipt_ids: tuple[str, ...],
    retry_of_run_id: str | None = None,
    expected_initial_basis: StateBinding | None = None,
) -> B4NativeAttempt:
    """Run a pre-ingested canonical-State attempt through the installed owner.

    Preflight occurs before creating an owned admission. The actual State producer
    must have committed the scenario's canonical State for this run/incident.
    When supplied, its expected binding is checked before any workflow dispatch.
    No hidden State is copied from the B3 reference configuration.
    """
    _require_installation(config, bridge)
    snapshot = await bridge.create(
        workflow_id, run_id, incident_id, trace_id, source_receipt_ids
    )
    if snapshot.execution.initial_basis.state_version < 0:
        raise ValueError("invalid original B4 canonical State")
    if (
        expected_initial_basis is not None
        and snapshot.execution.initial_basis != expected_initial_basis
    ):
        raise ValueError("B4 routing began from another canonical ingestion State")
    observed = await bridge.run_observed(workflow_id)
    return _attempt(config, observed.result.snapshot, observed, retry_of_run_id)


async def recover_b4_native_attempt(
    config: B4NativeConfigV7,
    bridge: B4OwnedWorkflowBridge,
    *,
    workflow_id: str,
    retry_of_run_id: str | None = None,
) -> B4NativeAttempt:
    """Read the original attempt, never redispatching a model or changing policy."""
    _require_installation(config, bridge)
    observed = await bridge.recover_observed(workflow_id)
    return _attempt(config, observed.result.snapshot, observed, retry_of_run_id)


async def inspect_unresolved_b4_native_attempt(
    config: B4NativeConfigV7,
    bridge: B4OwnedWorkflowBridge,
    *,
    workflow_id: str,
    retry_of_run_id: str | None = None,
) -> B4NativeAttempt:
    """Retain an uncertain owner snapshot without falsely claiming failed work."""
    _require_installation(config, bridge)
    snapshot = await bridge.inspect(workflow_id)
    return _attempt(config, snapshot, None, retry_of_run_id)


async def run_or_retain_b4_native_attempt(
    config: B4NativeConfigV7,
    bridge: B4OwnedWorkflowBridge,
    *,
    workflow_id: str,
    run_id: str,
    incident_id: str,
    trace_id: str,
    source_receipt_ids: tuple[str, ...],
    retry_of_run_id: str | None = None,
    expected_initial_basis: StateBinding | None = None,
) -> B4NativeAttempt:
    """Preserve a committed-unknown original owner attempt without redispatch.

    Only a known uncertain transaction/cleanup error permits inspecting the
    original owner after its run path. If the owner never committed its
    execution, inspection fails instead of inventing an attempt. Ordinary
    provider errors and task cancellation are not converted to successes.
    """
    try:
        return await run_b4_native_attempt(
            config, bridge, workflow_id=workflow_id, run_id=run_id,
            incident_id=incident_id, trace_id=trace_id,
            source_receipt_ids=source_receipt_ids,
            retry_of_run_id=retry_of_run_id,
            expected_initial_basis=expected_initial_basis,
        )
    except PersistenceError as error:
        if error.code not in ("COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED"):
            raise
        # Observe only. recover_observed() could submit terminal commands and
        # would be an unauthorized retry while COMMIT is still uncertain.
        return await inspect_unresolved_b4_native_attempt(
            config, bridge, workflow_id=workflow_id,
            retry_of_run_id=retry_of_run_id,
        )
