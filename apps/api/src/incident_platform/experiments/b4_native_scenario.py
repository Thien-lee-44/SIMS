"""Common scenario-ingestion entry point for native B4 owned benchmark attempts.

Uses the same canonical State producer and scenario delivery path as B3,
but records B4 under its distinct config/trace v7 identity. Only the installed
ADR0047 owner can route, mutate State, or commit a terminal outcome.
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace

from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.b4_native_records import B4NativeConfigV7, B4NativeRunV7
from incident_platform.experiments.b4_native_runner import (
    B4NativeAttempt,
    _require_b3_configuration,
    run_or_retain_b4_native_attempt,
    unresolved_b4_usage,
)
from incident_platform.experiments.benchmark_runner import benchmark_source
from incident_platform.experiments.common_runner import CommonAttemptEnvironment, _receipt_ids
from incident_platform.experiments.records import CostMeasurement, RunUsage
from incident_platform.experiments.runner import (
    _rejected_deliveries,
    _utc_text,
)
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import Measurement, RunContext
from incident_platform.persistence.errors import PersistenceError
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import ReplayConfig
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.tracing.model import ConfigRefV7, TraceRecordV7
from incident_platform.tracing.session import TraceSession

B4BridgeFactory = Callable[
    [RunContext, DurableToolStateSession, TraceSession],
    Awaitable[B4OwnedWorkflowBridge],
]


def _require_native_trace(value: object, message: str) -> TraceRecordV7:
    if isinstance(value, TraceRecordV7):
        return value
    raise ValueError(message)


def _uncertain_ingestion_attempt(
    config: B4NativeConfigV7,
    source: ScenarioDefinition,
    ingestion: TraceSession,
    *,
    run_id: str,
    incident_id: str,
    trace_id: str,
    retry_of_run_id: str | None,
) -> B4NativeAttempt:
    """Retain actual incomplete ingress without asserting a State commit or B4 calls."""
    source_trace = _require_native_trace(
        ingestion.snapshot(), "uncertain B4 ingestion lacks its original trace"
    )
    return B4NativeAttempt(
        record=B4NativeRunV7(
            schema_id="run_record", schema_version="7.0.0",
            configuration="B4", config_id=config.config_id,
            config_hash=config.config_hash,
            run_id=run_id, incident_id=incident_id, trace_id=trace_id,
            workflow_id=None, retry_of_run_id=retry_of_run_id,
            workflow_disposition="ingestion_unresolved",
            original_basis=None, final_active_basis=None,
            terminal_state=None,
            usage=unresolved_b4_usage(),
            routing_retrieval_admissions=0, routing_replan_admissions=0,
            action_event_count=None, original_journal_hash=None,
            ingestion_failure_code="commit-outcome-unknown",
        ),
        snapshot=None, observed=None,
        ingestion_trace=source_trace, planned_scenario=source,
    )


async def run_b4_native_scenario(
    config: B4NativeConfigV7,
    installed: CommonAttemptEnvironment,
    bridge_factory: B4BridgeFactory,
    *,
    run_id: str,
    incident_id: str,
    trace_id: str,
    ingestion_trace_id: str,
    workflow_id: str,
    retry_of_run_id: str | None = None,
) -> B4NativeAttempt:
    """Ingest exactly one frozen scenario, then drive the original B4 owner.

    Failed/unresolved ingestion never authorizes B4 routing. Caller keeps the
    planned run in the manifest as missing_or_unexecuted until an original
    attempt can be reconciled. No live provider choice is made here.
    """
    config = B4NativeConfigV7.model_validate(config)
    if installed.store is None:
        raise ValueError("native B4 requires authoritative durable State storage")
    if trace_id == ingestion_trace_id:
        raise ValueError("B4 ingestion trace and parent trace identities must differ")
    specific = _require_b3_configuration(config, "B4 requires original B3 State declarations")

    source = benchmark_source(config.reference_b3, installed)
    seed = installed.catalog.find(source.scenario_id, source.scenario_version)
    if seed is None:
        raise ValueError("original frozen B4 scenario source is unavailable")
    ingestion = TraceSession(
        TraceRecordV7(
            schema_id="trace_record",
            schema_version="7.0.0",
            run_id=run_id,
            trace_id=ingestion_trace_id,
            incident_id=incident_id,
            config=ConfigRefV7(
                schema_id="experiment_config",
                schema_version="7.0.0",
                config_id=config.config_id,
                config_hash=config.config_hash,
            ),
            retry_of_run_id=retry_of_run_id,
            capture_status="open",
            limits=config.reference_b3.common_factors.resources.trace_limits,
            events=(),
        ),
        new_id=installed.new_id,
        clock=installed.clock,
        monotonic=installed.monotonic,
    )
    builder = DurableB2StateSession(
        specific.initial_state_declarations.build(run_id=run_id, incident_id=incident_id),
        store=installed.store,
        actor=DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
        new_id=installed.new_id,
        created_at=lambda: _utc_text(installed.clock()),
        trace=ingestion,
    )
    loaded = LoadedScenario(
        ScenarioRunContext(
            source.scenario_id, source.scenario_version,
            source.scenario_instance_id, source.evidence_variant, seed.path,
        ),
        source.events,
    )
    try:
        await builder.initialize()
        observed_sink = installed.observe_ingestion(
            RunContext(run_id=run_id, incident_id=incident_id, trace_id=trace_id,
                       state_version=None, role=None), source, builder,
        )
        result = await _run_prepared_scenario(
            loaded,
            observed_sink,
            ReplayConfig(installed.replay_origin, "unpaced"),
            clock=installed.clock,
            monotonic=installed.monotonic,
            new_run_id=lambda: run_id,
        )
        # The scenario scheduler turns sink.submit() exceptions into a failed
        # replay result. Check the actual durable State owner *before* using
        # that result: an uncertain evidence/Delta COMMIT must not be recorded
        # as an ordinary failed ingestion or retried as a clean attempt.
        state_after_replay = builder.current_state
    except PersistenceError as error:
        if error.code not in ("COMMIT_OUTCOME_UNKNOWN", "STORAGE_CLEANUP_FAILED"):
            raise
        return _uncertain_ingestion_attempt(
            config, source, ingestion, run_id=run_id,
            incident_id=incident_id, trace_id=trace_id,
            retry_of_run_id=retry_of_run_id,
        )
    if result.execution_status != "completed" or _rejected_deliveries(result):
        # This attempt was executed through the original ingestion boundary,
        # but no B4 workflow/provider/terminal was created. Keep the run, not
        # just a missing manifest entry, and retain the actual ingestion trace.
        zero = Measurement.reported(0)
        failed_trace = ingestion.snapshot()
        if not isinstance(failed_trace, TraceRecordV7):
            raise ValueError("B4 ingestion failure lacks its original trace")
        return B4NativeAttempt(
            record=B4NativeRunV7(
                schema_id="run_record", schema_version="7.0.0",
                configuration="B4", config_id=config.config_id,
                config_hash=config.config_hash,
                run_id=run_id, incident_id=incident_id, trace_id=trace_id,
                workflow_id=None, retry_of_run_id=retry_of_run_id,
                workflow_disposition="ingestion_failed",
                original_basis=None, final_active_basis=None,
                terminal_state=None,
                usage=RunUsage(
                    agent_calls=zero, llm_calls=zero, tool_calls=zero,
                    retrieval_calls=zero, input_tokens=zero,
                    output_tokens=zero, provider_latency_ms=zero,
                    provider_cost=CostMeasurement.unavailable(
                        "the inference port reports no provider cost"
                    ),
                ),
                routing_retrieval_admissions=0, routing_replan_admissions=0,
                action_event_count=0, original_journal_hash=None,
                ingestion_failure_code=(
                    "scenario-run-failed"
                    if result.execution_status != "completed"
                    else "ingestion-rejected-events"
                ),
            ),
            snapshot=None, observed=None,
            ingestion_trace=failed_trace, planned_scenario=source,
        )
    trace = _require_native_trace(
        ingestion.seal(), "B4 ingestion produced an unexpected trace version"
    )
    original_basis = bind_incident_state(state_after_replay)
    receipts = _receipt_ids(trace)
    state_session = await DurableToolStateSession.recover(
        installed.store,
        snapshot_id=builder.snapshot_id,
        target=original_basis,
        receipt_ids=receipts,
    )
    parent = TraceSession(
        TraceRecordV7(
            schema_id="trace_record", schema_version="7.0.0",
            run_id=run_id, trace_id=trace_id, incident_id=incident_id,
            config=ConfigRefV7(
                schema_id="experiment_config", schema_version="7.0.0",
                config_id=config.config_id, config_hash=config.config_hash,
            ),
            retry_of_run_id=retry_of_run_id,
            capture_status="open",
            limits=config.reference_b3.common_factors.resources.trace_limits,
            events=(),
        ),
        new_id=installed.new_id,
        clock=installed.clock,
        monotonic=installed.monotonic,
    )
    context = RunContext(
        run_id=run_id, incident_id=incident_id,
        trace_id=trace_id, state_version=original_basis.state_version, role=None,
    )
    bridge = await bridge_factory(context, state_session, parent)
    bridge.require_state_store(installed.store)
    bridge.require_parent_trace(parent)
    attempt = await run_or_retain_b4_native_attempt(
        config, bridge,
        workflow_id=workflow_id,
        run_id=run_id,
        incident_id=incident_id,
        trace_id=trace_id,
        source_receipt_ids=(),
        retry_of_run_id=retry_of_run_id,
        expected_initial_basis=original_basis,
    )
    if attempt.record.original_basis != original_basis:
        raise ValueError("B4 routing began from another canonical ingestion State")
    parent_trace = (
        parent.seal()
        if attempt.record.workflow_disposition in ("assessed_terminal", "policy_terminal")
        else parent.snapshot()
    )
    parent_trace = _require_native_trace(
        parent_trace, "B4 owner produced an unexpected parent trace version"
    )
    return replace(
        attempt, ingestion_trace=trace, parent_trace=parent_trace,
        planned_scenario=source,
    )
