"""Output3 single-agent adapter over the shared benchmark attempt lifecycle."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    bind_raw_evidence,
)
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.batch import BatchPreflightError, _InMemoryAttemptLog
from incident_platform.experiments.common_execution_record import (
    CommonExecutionRecord,
    ObservedToolExecution,
)
from incident_platform.experiments.common_usage import common_usage
from incident_platform.experiments.identities import _canonical, _scenario_snapshot
from incident_platform.experiments.output_config_hash import ConfigHashV5
from incident_platform.experiments.output_config_identity import verify_identities_v5
from incident_platform.experiments.output_execution_records import (
    ExperimentConfigV5,
    RunRecordV5,
    StateSingleAgent,
    require_single_agent_producer,
)
from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
from incident_platform.experiments.raw_tool_application import RawToolApplication
from incident_platform.experiments.records import ArtifactRefs
from incident_platform.experiments.runner import (
    Clock,
    IdSource,
    Monotonic,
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
from incident_platform.experiments.source_material import SourceMaterial
from incident_platform.experiments.source_tool_update import SourceToolUpdate
from incident_platform.experiments.state_tool_application import StateToolApplication
from incident_platform.experiments.tool_loop import CommonToolLoop, ToolTurn
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import InferenceResult, RunContext
from incident_platform.inference.port import InferenceAdapter, InMemoryCallRecorder
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)
from incident_platform.output.common_acceptance import CommonAcceptanceResult
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.full_validator import ExecutionCounts
from incident_platform.persistence.store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog, select_catalog_release
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import EvidenceSink, ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.delta import DeltaActor
from incident_platform.tools.model import ToolExecution
from incident_platform.tracing.model import (
    ConfigRefV5,
    FinishedEvent,
    InputRef,
    ReceiptClaim,
    StateResult,
    TraceRecordV5,
    TraceRecordV6,
    TraceRecordV7,
)
from incident_platform.tracing.session import TraceSession

RawApplicationFactory = Callable[[RunContext, IngestedRawEvidence, RawEvidenceScope], RawToolApplication]
StateApplicationFactory = Callable[[RunContext, DurableToolStateSession, TraceSession], Awaitable[StateToolApplication]]
IngestionSinkFactory = Callable[[RunContext, ScenarioDefinition, EvidenceSink], EvidenceSink]


@dataclass(frozen=True)
class CommonAttemptEnvironment:
    catalog: ValidatedCatalog
    adapter_factory: Callable[[], InferenceAdapter]
    raw_application: RawApplicationFactory
    state_application: StateApplicationFactory
    store: PostgresStore | None
    replay_origin: datetime
    new_id: IdSource
    clock: Clock
    monotonic: Monotonic
    ingestion_sink: IngestionSinkFactory | None = None

    def observe_ingestion(
        self, context: RunContext, source: ScenarioDefinition, sink: EvidenceSink,
    ) -> EvidenceSink:
        """Install an optional original-delivery observer before replay, never after it.

        The factory receives the actual canonical sink. Failure is not replaced
        by an unobserved replay; source owners must independently check the
        resulting canonical store before using any retained observation.
        """
        return sink if self.ingestion_sink is None else self.ingestion_sink(context, source, sink)


@dataclass(frozen=True)
class CommonAttemptResult:
    record: RunRecordV5
    execution: CommonExecutionRecord
    planned_scenario: ScenarioDefinition
    action_trace: TraceRecordV5
    ingestion_trace: TraceRecordV5
    canonical_evidence: tuple[AnyEvidenceRecord, ...]
    inputs: dict[str, bytes]
    initial_snapshot_id: str | None
    state_receipt_ids: tuple[str, ...]
    observation_receipt_ids: tuple[str, ...]
    pending_observation_receipt: str | None
    pending_state_receipt: str | None
    source_material: tuple[SourceMaterial, ...]


class InMemoryCommonAttemptLog(_InMemoryAttemptLog[CommonAttemptResult]):
    """The shared collision-safe reservation lifecycle, not checkpoint authority."""


class _Recorder:
    def __init__(self) -> None:
        self.observed: CommonAcceptanceResult | None = None

    def record(self, result: CommonAcceptanceResult) -> None:
        if self.observed is not None:
            raise ValueError("original acceptance callback repeated")
        self.observed = result


class _SelectedApplication:
    """Bind installed source consumers to this attempt's actual ingestion/storage."""

    def __init__(self, application: RawToolApplication | StateToolApplication,
                 raw: RawEvidenceScope | None, state: DurableToolStateSession | None) -> None:
        self._application, self._raw, self._state = application, raw, state

    async def prepare(self, counts: ExecutionCounts) -> ToolTurn:
        turn = await self._application.prepare(counts)
        basis = turn.context.basis
        if self._raw is not None:
            if not isinstance(basis, BoundRawBasis) or basis.scope != self._raw:
                raise ValueError("installed raw consumer differs from actual complete ingestion")
        else:
            if self._state is None or not isinstance(basis, StateOutputBasis):
                raise ValueError("installed State consumer lacks actual durable authority")
            current = await self._state.check_current()
            if basis.state != bind_incident_state(current):
                raise ValueError("installed State consumer differs from actual store head")
        return turn

    async def consume(self, execution: ToolExecution) -> SourceToolUpdate | None:
        return await self._application.consume(execution)


def common_source(config: ExperimentConfigV5, environment: CommonAttemptEnvironment) -> ScenarioDefinition:
    case = config.scenario
    (seed,) = select_catalog_release(environment.catalog, ((case.scenario_id, case.scenario_version),))
    source = _scenario_snapshot(generate_variant(snapshot_scenario_base(seed.base), case.evidence_variant).instance)
    verify_identities_v5(config, source, replay_origin=environment.replay_origin)
    return source


def common_trace(config: ExperimentConfigV5, context: RunContext, environment: CommonAttemptEnvironment,
                 retry: str | None) -> TraceSession:
    assert isinstance(config.config_hash, ConfigHashV5)
    return TraceSession(TraceRecordV5(
        schema_id="trace_record", schema_version="5.0.0", run_id=context.run_id,
        trace_id=context.trace_id, incident_id=context.incident_id,
        config=ConfigRefV5(schema_id="experiment_config", schema_version="5.0.0",
                          config_id=config.config_id, config_hash=config.config_hash),
        retry_of_run_id=retry, capture_status="open", limits=config.common_factors.resources.trace_limits,
        events=(),
    ), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)


def _receipt_ids(trace: TraceRecordV5 | TraceRecordV6 | TraceRecordV7) -> tuple[str, ...]:
    return tuple(event.details.result.commitment.receipt_id for event in trace.events
                 if isinstance(event, FinishedEvent) and isinstance(event.details.result, StateResult)
                 and isinstance(event.details.result.commitment, ReceiptClaim))


async def run_common_attempt(
    config: ExperimentConfigV5, environment: CommonAttemptEnvironment,
    log: InMemoryCommonAttemptLog, *, retry_of_run_id: str | None = None,
) -> CommonAttemptResult:
    checked = ExperimentConfigV5.model_validate(config)
    specific = require_single_agent_producer(checked)
    source = common_source(checked, environment)
    common = checked.common_factors
    if checked.configuration == "B2" and environment.store is None:
        raise BatchPreflightError("State-B2 requires an installed durable store")
    prior = [a for a in log.attempts if a.record.config_id == checked.config_id]
    if prior:
        if prior[-1].record.state_commit_status == "unresolved":
            raise BatchPreflightError("unresolved commit requires independent reconciliation before retry")
        if (retry_of_run_id != prior[-1].record.run_id or len(prior) >= common.inference.retry.max_attempts
            or prior[-1].record.failure_class not in common.inference.retry.retry_on
            or any(a.record.config_hash != checked.config_hash
                   or _canonical(a.planned_scenario.model_dump(mode="json", exclude_unset=True))
                   != _canonical(source.model_dump(mode="json", exclude_unset=True)) for a in prior)):
            raise BatchPreflightError("retry differs from original frozen attempt or its bounds")
    elif retry_of_run_id is not None:
        raise BatchPreflightError("retry parent is unavailable")
    resources = SingleAgentResources(**common.resources.model_dump(mode="json"),
                                     prompt=specific.prompt, instructions=specific.instructions)
    trace: TraceSession
    ingestion: TraceSession
    raw_store = InMemoryEvidenceCanonicalStore()
    builder: DurableB2StateSession | None = None
    state_session: DurableToolStateSession | None = None
    application: RawToolApplication | StateToolApplication | None = None
    loop: CommonToolLoop | None = None
    raw_scope: RawEvidenceScope | None = None
    evidence: tuple[AnyEvidenceRecord, ...] = ()
    ingestion_receipts: tuple[str, ...] = ()

    def prepare(context: RunContext) -> None:
        nonlocal trace, ingestion
        trace = common_trace(checked, context, environment, retry_of_run_id)
        ingestion_context = context.model_copy(update={"trace_id": environment.new_id()})
        if ingestion_context.trace_id == context.trace_id:
            raise ValueError("ingestion and inference require distinct trace identities")
        ingestion = common_trace(checked, ingestion_context, environment, retry_of_run_id)

    async def execute(context: RunContext, recorder: InMemoryCallRecorder, progress: _Progress,
                      finish: _Finish[CommonAttemptResult]) -> CommonAttemptResult:
        nonlocal builder, state_session, application, loop, raw_scope, evidence, ingestion_receipts
        sink: EvidenceIngestionService | DurableB2StateSession
        if isinstance(specific, StateSingleAgent):
            assert environment.store is not None
            builder = DurableB2StateSession(specific.initial_state_declarations.build(
                run_id=context.run_id, incident_id=context.incident_id), store=environment.store,
                actor=DeltaActor(kind="service", actor_id="b2-state-builder", role=None),
                new_id=environment.new_id, created_at=lambda: _utc_text(environment.clock()), trace=ingestion)
            await builder.initialize()
            sink = builder
        else:
            sink = EvidenceIngestionService(raw_store)
        seed = environment.catalog.find(source.scenario_id, source.scenario_version)
        assert seed is not None
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_version,
            source.scenario_instance_id, source.evidence_variant, seed.path), source.events)
        observed_sink = environment.observe_ingestion(context, source, sink)
        progress.scenario = await _run_prepared_scenario(loaded, observed_sink,
            ReplayConfig(environment.replay_origin, "unpaced"), clock=environment.clock,
            monotonic=environment.monotonic, new_run_id=lambda: context.run_id)
        if progress.scenario.execution_status != "completed":
            return finish("failed", ("scenario_failed", _scenario_failure(progress.scenario)))
        if rejected := _rejected_deliveries(progress.scenario):
            return finish("failed", ("scenario_failed", {"code": "INGESTION_REJECTED_EVENTS", "events": rejected}))
        if builder is not None:
            assert environment.store is not None
            evidence = builder.history.canonical_evidence_records
            snapshot = ingestion.snapshot()
            assert isinstance(snapshot, TraceRecordV5)
            ingestion_receipts = _receipt_ids(snapshot)
            state_session = await DurableToolStateSession.recover(environment.store,
                snapshot_id=builder.snapshot_id, target=bind_incident_state(builder.current_state),
                receipt_ids=ingestion_receipts)
            application = await environment.state_application(context, state_session, trace)
        else:
            key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                selection_id=context.run_id, selection_policy_id="complete-canonical-ingestion",
                selection_policy_version="1.0.0")
            owner = IngestedRawEvidence(raw_store, key)
            raw_scope = bind_raw_evidence(key, owner)
            evidence = tuple(item.record for item in raw_store.accepted if item.delivery.run_id == context.run_id)
            application = environment.raw_application(context, owner, raw_scope)
        assert checked.configuration in ("B1", "B2")
        loop = CommonToolLoop(configuration=checked.configuration, context=context, resources=resources,
            model=common.model, settings=common.inference.settings.model_copy(update={"seed": checked.randomness.requested_seed}),
            acceptance_policy=common.acceptance, timeout_ms=common.inference.timeout_ms,
            adapter=environment.adapter_factory(), application=_SelectedApplication(application, raw_scope, state_session), trace=trace,
            recorder=_Recorder(), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)
        progress.stage = "inference"
        result = await loop.run()
        if result.status != "completed" or result.acceptance is None:
            last_call = loop.results[-1] if loop.results else None
            if last_call is not None and last_call.status != "completed":
                details = _call_error_details(last_call)
                if last_call.status == "timeout":
                    return finish("timeout", ("timeout", details))
                if last_call.status == "provider_error":
                    return finish("failed", ("provider_error", details))
                return finish("failed", ("inference_rejected", details))
            reason = result.reason or "tool-loop-failed"
            if reason == "invalid-semantic-payload":
                return finish("failed", ("invalid_output", {"stage": "semantic_payload", "reason": reason}))
            return finish("failed", ("runner_error", {"stage": "tools", "status": result.status, "reason": reason}))
        if result.acceptance.outcome == "failed":
            return finish("failed", ("runner_error", {"stage": "acceptance", "status": "failed",
                "reason": "acceptance-dependency-failure"}))
        terminal = {"accepted_recommendation": "final_recommendation", "information_required": "information_required",
                    "human_handoff": "human_handoff"}.get(result.acceptance.outcome)
        if terminal is None:
            return finish("failed", ("invalid_output", {"stage": "acceptance"}))
        return finish("completed", None, terminal)

    def build(context: RunContext, progress: _Progress, calls: tuple[InferenceResult, ...],
              outcome: _Outcome) -> CommonAttemptResult:
        execution = CommonExecutionRecord(schema_id="common_execution", schema_version="1.0.0",
            run_id=context.run_id, trace_id=context.trace_id, incident_id=context.incident_id,
            adapter_id="common-single-agent-tools", adapter_version="1.0.0",
            tool_updates=application.tool_updates if isinstance(application, StateToolApplication) else (),
            scenario_run=_scenario_artifact(progress.scenario), requests=loop.requests if loop else (),
            calls=loop.results if loop else (), request_contexts=loop.request_contexts if loop else (),
            payload_scopes=loop.payload_scopes if loop else (), payload_adaptation=loop.payload_adaptation if loop else None,
            tools=tuple(ObservedToolExecution(action_id=t.action_id, status=t.status,
                result_ref=InputRef(input_id="tool-result-" + sha256(t.action_id.encode()).hexdigest(), representation="tool_result")
                if t.result is not None else None, error_code=t.error_code, handler_invoked=t.handler_invoked)
                for t in loop.tools) if loop else (), acceptance=loop.acceptance_record if loop else None)
        action, input_trace = trace.snapshot(), ingestion.snapshot()
        assert isinstance(action, TraceRecordV5) and isinstance(input_trace, TraceRecordV5)
        basis: CommonBasis | None = BoundRawBasis(kind="raw_evidence", scope=raw_scope) if raw_scope else None
        commitment = "not_applicable" if checked.configuration == "B1" else "not_started"
        if builder is not None and state_session is None:
            commitment = "unresolved"
        receipts = ingestion_receipts
        if state_session is not None:
            if state_session.pending_receipt is not None:
                commitment = "unresolved"
            else:
                basis = StateOutputBasis(kind="state", state=bind_incident_state(state_session.current_state))
                commitment = "confirmed_durable"
                receipts = tuple(r.receipt_id for r in state_session.history.receipts)
        pending = application.pending_observation_receipt if isinstance(application, StateToolApplication) else None
        if pending is not None:
            commitment, basis = "unresolved", None
        failure = outcome.failure
        last = execution.calls[-1] if execution.calls else None
        prefix = f"runs/{context.run_id}"
        record = RunRecordV5.model_validate({"schema_id": "run_record", "schema_version": "5.0.0",
            "run_id": context.run_id, "config_id": checked.config_id, "suite_id": checked.suite_id, "batch_id": checked.batch_id,
            "configuration": checked.configuration, "adapter_id": execution.adapter_id, "adapter_version": execution.adapter_version,
            "config_hash": checked.config_hash, "shared_factors_fingerprint": checked.shared_factors_fingerprint,
            "scenario_id": source.scenario_id, "scenario_version": source.scenario_version, "scenario_instance_id": source.scenario_instance_id,
            "evidence_variant": source.evidence_variant, "repetition_index": checked.repetition_index,
            "seed": effective_seed(last), "seed_support": seed_support(last), "trace_id": context.trace_id, "incident_id": context.incident_id,
            "started_at": outcome.started_at, "finished_at": outcome.finished_at, "duration_ms": outcome.duration_ms,
            "execution_status": outcome.status, "terminal_outcome": outcome.terminal_outcome,
            "failure_class": failure[0] if failure else None, "failure_details": failure[1] if failure else None,
            "retry_of_run_id": outcome.retry_of_run_id,
            "artifact_refs": ArtifactRefs(raw_output=f"{prefix}/raw-output.txt" if last and last.completion_text is not None else None,
                validated_output=f"{prefix}/output.json" if execution.acceptance and execution.acceptance.result.output else None,
                trace=f"{prefix}/trace.json"), "usage": common_usage(execution), "final_basis": basis, "state_commit_status": commitment})
        return CommonAttemptResult(record, execution, source, action, input_trace, evidence,
            loop.retained_inputs if loop else {}, builder.snapshot_id if builder else None, receipts,
            application.observation_receipt_ids if isinstance(application, StateToolApplication) else (), pending,
            state_session.pending_receipt if state_session is not None else None,
            application.source_material if application is not None else ())

    incident = "inc-" + sha256(f"{checked.suite_id}/{checked.batch_id}/{checked.config_id}".encode()).hexdigest()[:24]
    return await run_attempt_lifecycle(environment, incident_id=incident, reserve=log.reserve, add=log.add,
        build=build, prepare=prepare, execute=execute, retry_of_run_id=retry_of_run_id)
