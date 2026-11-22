"""B1/B2/B3 adapters over one scenario/attempt lifecycle and actual owned producers."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256

from pydantic import JsonValue

from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.batch import BatchPreflightError, _InMemoryAttemptLog
from incident_platform.experiments.benchmark_artifacts import BenchmarkAttempt
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    FixedRoleConfigurationV6,
    SingleAgentConfigurationV6,
)
from incident_platform.experiments.benchmark_config_hash import ConfigHashV6
from incident_platform.experiments.benchmark_config_identity import verify_identities_v6
from incident_platform.experiments.benchmark_plan import PendingBenchmarkAttempt
from incident_platform.experiments.benchmark_roles import (
    BenchmarkRoleProducer,
    role_execution_record,
)
from incident_platform.experiments.benchmark_run_record import RunRecordV6
from incident_platform.experiments.benchmark_single import NeutralSingleAttempt
from incident_platform.experiments.benchmark_state_history import (
    ActiveBenchmarkHistory,
    capture_active_history,
    uncertain_state_outcome,
)
from incident_platform.experiments.benchmark_usage import benchmark_usage
from incident_platform.experiments.common_recovery import CommonRecoveryRecord
from incident_platform.experiments.common_runner import CommonAttemptEnvironment, _receipt_ids
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.records import ArtifactRefs, FailureClass
from incident_platform.experiments.role_sop_rejection import model_sop_delta_rejection
from incident_platform.experiments.runner import (
    _call_error_details,
    _Finish,
    _Outcome,
    _Progress,
    _rejected_deliveries,
    _scenario_artifact,
    _scenario_failure,
    _utc_text,
    effective_seed,
    run_attempt_lifecycle,
    seed_support,
)
from incident_platform.experiments.scenario_inputs import snapshot_scenario_base
from incident_platform.experiments.terminal_action import TerminalActionRecord
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import InferenceResult, RunContext
from incident_platform.inference.port import InMemoryCallRecorder
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.role_episode_records import EpisodeAdmitted, ResponseConsumed
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_producer import RoleSourceSelectionFactory
from incident_platform.persistence.role_tool_records import (
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolReserved,
)
from incident_platform.scenario.catalog import select_catalog_release
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.tracing.model import ConfigRefV6, TraceRecordV6
from incident_platform.tracing.session import TraceSession


def _provider_failure(execution: CommonExecutionRecordV2 | None) -> tuple[FailureClass, dict[str, JsonValue]] | None:
    if execution is None or not execution.call_prefix or execution.call_prefix[-1].result is None:
        return None
    result = execution.call_prefix[-1].result
    if result.status == "timeout":
        return "timeout", _call_error_details(result)
    if result.status == "provider_error":
        return "provider_error", _call_error_details(result)
    if result.status == "rejected":
        return "inference_rejected", _call_error_details(result)
    return None


def _finish_observed_failure(
    finish: _Finish[BenchmarkAttempt],
    failure: tuple[FailureClass, dict[str, JsonValue]],
) -> BenchmarkAttempt:
    # Run6 distinguishes a timed-out original call from other failed attempts.
    # Keeping its failure class with a generic "failed" status rejects the record
    # before its timeout observation can be retained in the shared archive.
    return finish("timeout" if failure[0] == "timeout" else "failed", failure)


@dataclass(frozen=True)
class RoleInstallation:
    sources: SourceObservationStore
    source_factory: RoleSourceSelectionFactory
    owner_id: str


RoleFactory = Callable[[RunContext], Awaitable[RoleInstallation]]
SessionRoleFactory = Callable[
    [RunContext, DurableToolStateSession, TraceSession],
    Awaitable[RoleInstallation],
]
TerminalConsumer = Callable[[NeutralSingleAttempt | BenchmarkRoleProducer, PendingBenchmarkAttempt, Callable[[tuple[TerminalActionRecord, ...]], Awaitable[None]]], Awaitable[tuple[TerminalActionRecord, ...]]]


@dataclass(frozen=True)
class BenchmarkEnvironment:
    common: CommonAttemptEnvironment
    roles: RoleFactory | None
    terminal_sources: SourceObservationStore | None = None
    session_roles: SessionRoleFactory | None = None

    async def install_fixed_roles(
        self,
        context: RunContext,
        builder: DurableB2StateSession,
        trace: TraceSession,
        ingestion_receipts: tuple[str, ...],
    ) -> RoleInstallation:
        """Install one role strategy bound to the canonical ingestion owner."""
        store = self.common.store
        assert store is not None
        if self.session_roles is not None:
            # The session-aware strategy consumes the original recovered State;
            # never fall back to the context-only strategy when recovery fails.
            session = await DurableToolStateSession.recover(
                store,
                snapshot_id=builder.snapshot_id,
                target=bind_incident_state(builder.current_state),
                receipt_ids=ingestion_receipts,
            )
            selected = await self.session_roles(context, session, trace)
        elif self.roles is not None:
            selected = await self.roles(context)
        else:
            raise ValueError("B3 role installation is unavailable")
        if selected.sources.engine is not store.engine:
            raise ValueError("role journal and canonical ingestion must share actual store")
        return selected


class BenchmarkAttemptLog(_InMemoryAttemptLog[BenchmarkAttempt]):
    """Attempt observations and live settlement checks; neither grants resume authority."""

    def __init__(self) -> None:
        super().__init__()
        self._settlement: dict[str, Callable[[], bool]] = {}

    def bind_settlement(self, run_id: str, check: Callable[[], bool]) -> None:
        if run_id in self._settlement:
            raise ValueError("original attempt settlement owner already installed")
        self._settlement[run_id] = check

    def can_finalize(self, pending: ReservedAttempt) -> bool:
        check = self._settlement.get(pending.run_id)
        return check is not None and check()


def benchmark_source(config: ExperimentConfigV6, environment: CommonAttemptEnvironment) -> ScenarioDefinition:
    (seed,) = select_catalog_release(environment.catalog, ((config.scenario.scenario_id, config.scenario.scenario_version),))
    source = generate_variant(snapshot_scenario_base(seed.base), config.scenario.evidence_variant).instance
    verify_identities_v6(config, source, replay_origin=environment.replay_origin)
    return source


def benchmark_trace(config: ExperimentConfigV6, context: RunContext, environment: CommonAttemptEnvironment, retry: str | None) -> TraceSession:
    assert isinstance(config.config_hash, ConfigHashV6)
    return TraceSession(TraceRecordV6(schema_id="trace_record", schema_version="6.0.0",
        run_id=context.run_id, trace_id=context.trace_id, incident_id=context.incident_id,
        config=ConfigRefV6(schema_id="experiment_config", schema_version="6.0.0", config_id=config.config_id, config_hash=config.config_hash),
        retry_of_run_id=retry, capture_status="open", limits=config.common_factors.resources.trace_limits, events=()),
        new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)


def _role_recovery(history: ToolEpisodeHistory | None, builder: DurableB2StateSession | None,
                   context: RunContext, ingestion_receipts: tuple[str, ...], producer: BenchmarkRoleProducer | None,
                   inputs: dict[str, bytes]) -> CommonRecoveryRecord:
    states = list(ingestion_receipts)
    observed = []
    pending = None
    if history is not None:
        for event in history.events:
            value = event.observation
            if isinstance(value, EpisodeAdmitted) and value.counter_receipt_id is not None:
                states.append(value.counter_receipt_id)
            elif isinstance(value, ResponseConsumed):
                states.extend(value.proposal_receipt_ids)
            elif isinstance(value, SourceToolCommitted) and value.state_receipt_id is not None:
                states.append(value.state_receipt_id)
            elif isinstance(value, SourceToolReserved):
                pending = value.observation_receipt_id
            elif isinstance(value, SourceToolObserved) and value.result is not None:
                if pending is not None:
                    observed.append(pending)
                    pending = None
            elif isinstance(value, SourceRefreshReserved):
                pending = value.receipt_id
            elif isinstance(value, SourceRefreshObserved):
                observed.append(value.receipt_id)
                pending = None
    return CommonRecoveryRecord(schema_id="common_recovery", schema_version="1.0.0",
        run_id=context.run_id, incident_id=context.incident_id,
        canonical_evidence=tuple(dump_evidence(value) for value in builder.history.canonical_evidence_records) if builder else (),
        initial_snapshot_id=builder.snapshot_id if builder else None, state_receipt_ids=tuple(value for value in states if producer is None or value != producer.pending_state_receipt),
        observation_receipt_ids=tuple(observed), pending_observation_receipt=pending, pending_state_receipt=producer.pending_state_receipt if producer else None,
        input_keys=tuple(inputs), source_material=producer.material_capture.records if producer else ())


async def run_benchmark_attempt(config: ExperimentConfigV6, installed: BenchmarkEnvironment,
    log: BenchmarkAttemptLog, *, reservation: ReservedAttempt,
    publish: Callable[[PendingBenchmarkAttempt], Awaitable[None]], terminal: TerminalConsumer,
) -> BenchmarkAttempt:
    checked = ExperimentConfigV6.model_validate(config)
    environment = installed.common
    source = benchmark_source(checked, environment)
    specific = checked.configuration_specific
    initial = specific.initial_state_declarations
    # Config6 validates that only raw B1 omits initial State.
    owns_state = initial is not None
    if owns_state and environment.store is None:
        raise BatchPreflightError("State benchmark requires genuine installed durable store")
    if reservation.config_id != checked.config_id:
        raise BatchPreflightError("attempt reservation differs from actual configuration")
    trace: TraceSession
    ingestion: TraceSession
    single: NeutralSingleAttempt | None = None
    roles: BenchmarkRoleProducer | None = None
    history: ToolEpisodeHistory | None = None
    builder: DurableB2StateSession | None = None
    ingestion_receipts: tuple[str, ...] = ()
    actions: tuple[TerminalActionRecord, ...] = ()
    scenario = None
    unresolved = False
    active_history: ActiveBenchmarkHistory | None = None
    publisher = publish

    def can_finalize() -> bool:
        if unresolved or any(action.status in {"running", "unresolved"} for action in actions):
            return False
        if roles is not None:
            return roles.is_settled(reservation.run_id)
        return single is None or single.is_settled()

    log.bind_settlement(reservation.run_id, can_finalize)

    async def retain_snapshot(value: PendingBenchmarkAttempt) -> None:
        nonlocal active_history
        if (builder is not None and environment.store is not None
            and not (single is not None and single.state is not None and single.state.pending_receipt is not None)
            and not unresolved):
            target = history.basis if history is not None else bind_incident_state(
                single.state.current_state if single is not None and single.state is not None else builder.current_state)
            active_history = await capture_active_history(environment.store, builder.snapshot_id, target)
        await publisher(value.model_copy(update={"active_history": active_history}))

    def prepare(context: RunContext) -> None:
        nonlocal trace, ingestion, single
        if (context.run_id, context.trace_id) != (reservation.run_id, reservation.trace_id):
            raise ValueError("lifecycle must consume original reserved identities")
        trace = benchmark_trace(checked, context, environment, reservation.retry_of_run_id)
        ingestion = benchmark_trace(checked, context.model_copy(update={"trace_id": environment.new_id()}), environment, reservation.retry_of_run_id)
        if ingestion.context_ids[1] == context.trace_id:
            raise ValueError("actual ingestion and action traces must remain distinct")
        if isinstance(specific, SingleAgentConfigurationV6):
            single = NeutralSingleAttempt(checked, environment, context, reservation, trace, ingestion, retain_snapshot)

    def snapshot(context: RunContext) -> PendingBenchmarkAttempt:
        if single is not None:
            return single.snapshot().model_copy(update={"terminal_actions": actions, "active_history": active_history})
        action, ingested = trace.snapshot(), ingestion.snapshot()
        assert isinstance(action, TraceRecordV6) and isinstance(ingested, TraceRecordV6)
        execution = role_execution_record(history, _scenario_artifact(scenario)) if history is not None else None
        inputs = {}
        if execution is not None:
            assert history is not None
            from incident_platform.experiments.role_replay import typed_bytes
            inputs = {request.call_id + ":inference_request": typed_bytes(request) for request in execution.requests}
            for event in history.events:
                observed = event.observation
                if isinstance(observed, SourceToolObserved) and observed.result is not None:
                    reference = next(tool.result_ref for tool in execution.tools if tool.action_id == observed.action_id)
                    assert reference is not None
                    inputs[reference.input_id + ":" + reference.representation] = typed_bytes(observed.result)
            if history.acceptance is not None:
                inputs["output-" + sha256(history.acceptance.planning_call_id.encode()).hexdigest() + ":structured_output"] = typed_bytes(history.acceptance.candidate)
        return PendingBenchmarkAttempt(reservation=reservation, execution=execution, action_trace=action,
            ingestion_trace=ingested, recovery=_role_recovery(history, builder, context, ingestion_receipts, roles, inputs),
            inputs={key: value.decode() for key, value in inputs.items()}, terminal_actions=actions)

    async def execute(context: RunContext, recorder: InMemoryCallRecorder, progress: _Progress,
                      finish: _Finish[BenchmarkAttempt]) -> BenchmarkAttempt:
        nonlocal builder, roles, history, ingestion_receipts, actions, scenario, unresolved
        raw_store = InMemoryEvidenceCanonicalStore()
        if initial is not None:
            assert environment.store is not None
            builder = DurableB2StateSession(initial.build(run_id=context.run_id, incident_id=context.incident_id),
                store=environment.store, actor=DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
                new_id=environment.new_id, created_at=lambda: _utc_text(environment.clock()), trace=ingestion)
            await builder.initialize()
        seed = environment.catalog.find(source.scenario_id, source.scenario_version)
        assert seed is not None
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_version,
            source.scenario_instance_id, source.evidence_variant, seed.path), source.events)
        observed_sink = environment.observe_ingestion(
            context, source, builder if builder else EvidenceIngestionService(raw_store),
        )
        scenario = progress.scenario = await _run_prepared_scenario(loaded,
            observed_sink, ReplayConfig(environment.replay_origin, "unpaced"),
            clock=environment.clock, monotonic=environment.monotonic, new_run_id=lambda: context.run_id)
        if single is not None:
            single.scenario, single.builder = scenario, builder
        if scenario.execution_status != "completed":
            return finish("failed", ("scenario_failed", _scenario_failure(scenario)))
        if rejected := _rejected_deliveries(scenario):
            return finish("failed", ("scenario_failed", {"code": "INGESTION_REJECTED_EVENTS", "events": rejected}))
        ingestion_snapshot = ingestion.snapshot()
        assert isinstance(ingestion_snapshot, TraceRecordV6)
        ingestion_receipts = _receipt_ids(ingestion_snapshot)
        progress.stage = "inference"
        if single is not None:
            result = await single.execute(builder=builder, raw_store=raw_store, ingestion_receipts=ingestion_receipts)
            acceptance = result.acceptance
            if result.status != "completed" or acceptance is None:
                if result.reason == "invalid-semantic-payload":
                    return finish("failed", ("invalid_output", {"stage": "semantic-payload"}))
                return _finish_observed_failure(finish, _provider_failure(snapshot(context).execution) or ("runner_error", {"stage": "inference", "reason": result.reason or "common-loop-failed"}))
        else:
            assert isinstance(specific, FixedRoleConfigurationV6) and builder is not None and environment.store is not None
            selected = await installed.install_fixed_roles(
                context, builder, trace, ingestion_receipts
            )

            async def capture(actual: ToolEpisodeHistory) -> None:
                nonlocal history
                history = actual
                await retain_snapshot(snapshot(context))

            roles = BenchmarkRoleProducer(selected.sources, owner_id=selected.owner_id, profile=specific.profile,
                adapter=environment.adapter_factory(), new_call_id=environment.new_id,
                clock=lambda: _utc_text(environment.clock()), source_factory=selected.source_factory,
                trace=trace, publish_history=capture)
            history = await roles.start(context.run_id, context.run_id, context.incident_id, context.trace_id)
            if history.execution.initial_basis != bind_incident_state(builder.current_state):
                raise ValueError("role initial State differs from actual ingestion final State")
            await retain_snapshot(snapshot(context))
            try:
                history = await roles.run(context.run_id)
            except (Exception, asyncio.CancelledError) as original:
                unresolved = uncertain_state_outcome(original)
                try:
                    history = await roles.inspect_structure(context.run_id)
                    await retain_snapshot(snapshot(context))
                except (Exception, asyncio.CancelledError) as inspection:  # noqa: BLE001 - preserve original failure and reservation
                    unresolved = True
                    original.add_note("original owned role inspection unavailable: " + type(inspection).__name__)
                if (isinstance(original, PersistenceError) and original.code == "OWNED_COMMON_CALL_FAILED"
                    and not unresolved and (observed_failure := _provider_failure(snapshot(context).execution))):
                    return _finish_observed_failure(finish, observed_failure)
                if (not unresolved and history is not None and roles.is_settled(context.run_id)
                        and model_sop_delta_rejection(history, original)):
                    # Model proposed a mismatching SOP State delta. The original
                    # transaction has rejected it; do not change the delta or
                    # mark the proposal accepted. Close trace and record a failed
                    # cell so later independent cells can still be evaluated.
                    roles.reject_invalid_role_action()
                    await retain_snapshot(snapshot(context))
                    return _finish_observed_failure(
                        finish, ("invalid_output", {
                            "stage": "roles",
                            "reason": "rejected-original-sop-applicability-proposal",
                            "violation_codes": ["SOP_RESULT_MISMATCH"],
                        }))
                raise
            actual = role_execution_record(history, _scenario_artifact(scenario))
            acceptance = actual.acceptance.result.restored() if actual.acceptance else None
            await retain_snapshot(snapshot(context))
        if acceptance is None or acceptance.outcome == "failed":
            return _finish_observed_failure(finish, _provider_failure(snapshot(context).execution) or ("runner_error", {"stage": "acceptance", "reason": "original-acceptance-failed"}))
        outcome = {"accepted_recommendation": "final_recommendation", "human_handoff": "human_handoff", "information_required": "information_required"}.get(acceptance.outcome)
        if outcome is None:
            return finish("failed", ("invalid_output", {"stage": "acceptance"}))
        if owns_state and outcome in {"final_recommendation", "human_handoff"}:
            adapter = single if single is not None else roles
            assert adapter is not None
            async def retain_actions(values: tuple[TerminalActionRecord, ...]) -> None:
                nonlocal actions
                actions = values
                await retain_snapshot(snapshot(context))

            try:
                actions = await terminal(adapter, snapshot(context), retain_actions)
            except (Exception, asyncio.CancelledError) as original:
                unresolved = uncertain_state_outcome(original)
                raise
            if not actions or actions[-1].outcome is None or actions[-1].outcome.disposition != "committed":
                return finish("failed", ("runner_error", {"stage": "terminal", "reason": "terminal-not-committed"}))
        return finish("completed", None, outcome)

    def build(context: RunContext, progress: _Progress, calls: tuple[InferenceResult, ...], outcome: _Outcome) -> BenchmarkAttempt:
        current = snapshot(context)
        execution = current.execution
        if execution is None:
            # No role dispatch/header was observed (e.g. failed ingestion). This is
            # an empty failed prefix, never an invented owned role execution.
            execution = CommonExecutionRecordV2(schema_id="common_execution", schema_version="2.0.0",
                run_id=context.run_id, trace_id=context.trace_id, incident_id=context.incident_id,
                adapter_id="owned-neutral-fixed-roles", adapter_version="1.0.0", scenario_run=_scenario_artifact(progress.scenario),
                call_prefix=(), payload_scopes=(), planning_call_id=None, payload_adaptation=None, candidate=None,
                verifier_call_id=None, acceptance=None, tools=(), tool_updates=(), role_execution=None, role_events=())
        assert current.action_trace is not None and current.ingestion_trace is not None and current.recovery is not None
        acceptance_basis = execution.acceptance.context.basis if execution.acceptance else None
        basis: CommonBasis | None = acceptance_basis
        commitment = "not_started" if owns_state else "not_applicable"
        if single is not None:
            if single.raw_scope is not None:
                basis = BoundRawBasis(kind="raw_evidence", scope=single.raw_scope)
            if single.state is not None and single.state.pending_receipt is None:
                commitment = "confirmed_durable"
                basis = acceptance_basis or StateOutputBasis(kind="state", state=bind_incident_state(single.state.current_state))
            elif builder is not None:
                commitment = "unresolved"
        elif history is not None:
            commitment = "confirmed_durable"
            basis = acceptance_basis or StateOutputBasis(kind="state", state=history.basis)
        if unresolved or current.recovery.pending_observation_receipt is not None or current.recovery.pending_state_receipt is not None or any(action.status in {"running", "unresolved"} for action in current.terminal_actions):
            commitment, basis = "unresolved", None
        failure = outcome.failure
        prefix = f"runs/{context.run_id}"
        planning = next((call for call in execution.calls if call.call_id == execution.planning_call_id), None)
        last = execution.calls[-1] if execution.calls else None
        record = RunRecordV6.model_validate({"schema_id": "run_record", "schema_version": "6.0.0",
            "run_id": context.run_id, "config_id": checked.config_id, "suite_id": checked.suite_id, "batch_id": checked.batch_id,
            "configuration": checked.configuration, "adapter_id": execution.adapter_id, "adapter_version": execution.adapter_version,
            "config_hash": checked.config_hash, "shared_factors_fingerprint": checked.shared_factors_fingerprint,
            "scenario_id": source.scenario_id, "scenario_version": source.scenario_version, "scenario_instance_id": source.scenario_instance_id,
            "evidence_variant": source.evidence_variant, "repetition_index": checked.repetition_index,
            "seed": effective_seed(last), "seed_support": seed_support(last), "trace_id": context.trace_id, "incident_id": context.incident_id,
            "started_at": outcome.started_at, "finished_at": outcome.finished_at, "duration_ms": outcome.duration_ms,
            "execution_status": outcome.status, "terminal_outcome": outcome.terminal_outcome,
            "failure_class": failure[0] if failure else None, "failure_details": failure[1] if failure else None,
            "retry_of_run_id": outcome.retry_of_run_id, "artifact_refs": ArtifactRefs(
                raw_output=f"{prefix}/raw-output.txt" if planning and planning.completion_text is not None else None,
                validated_output=f"{prefix}/output.json" if execution.acceptance and execution.acceptance.result.output else None,
                trace=f"{prefix}/trace.json"), "usage": benchmark_usage(execution), "final_basis": basis,
            "acceptance_basis": acceptance_basis, "terminal_actions": tuple(f"{prefix}/terminal-{i:04d}.json" for i in range(len(current.terminal_actions))),
            "state_commit_status": commitment})
        return BenchmarkAttempt(record, execution, source, current.action_trace, current.ingestion_trace,
            current.recovery, {key: value.encode() for key, value in current.inputs.items()}, current.terminal_actions, active_history)

    ids = iter((reservation.run_id, reservation.trace_id))
    from dataclasses import replace
    scoped = replace(environment, new_id=lambda: next(ids))
    incident = "inc-" + sha256(f"{checked.suite_id}/{checked.batch_id}/{checked.config_id}".encode()).hexdigest()[:24]
    return await run_attempt_lifecycle(scoped, incident_id=incident, reserve=log.reserve, add=log.add,
        build=build, prepare=prepare, execute=execute, retry_of_run_id=reservation.retry_of_run_id)
