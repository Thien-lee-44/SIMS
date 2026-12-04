"""Run a single agent with tools and check its structured output."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.experiment_hashes import ToolRunConfigHash
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.raw_evidence import (
    ALL_SAVED_EVIDENCE,
    RawEvidenceScope,
    RawSelectionKey,
    bind_raw_evidence,
)
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.inputs.case_inputs import copy_scenario_base
from incident_platform.experiments.inputs.input_hashes import (
    _copy_checked_scenario,
    check_and_encode_hash_input,
)
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.inputs.tool_run_hashes import check_tool_run_hashes
from incident_platform.experiments.runs.evidence_attempt import (
    INGESTION_REJECTED_EVENTS,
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
from incident_platform.experiments.runs.evidence_batch import (
    BatchPreflightError,
    _InMemoryAttemptLog,
)
from incident_platform.experiments.runs.save_state_for_run import SavedEvidenceStateSession
from incident_platform.experiments.runs.tool_loop import TOOL_LOOP_COMPLETED, CommonToolLoop
from incident_platform.experiments.sources.evidence_ingestion import IngestedRawEvidence
from incident_platform.experiments.sources.tools_for_evidence import RawToolApplication
from incident_platform.experiments.storage.output_run_records import (
    TOOL_RUN,
    SourceToolRunRecord,
    SourceToolRunSettings,
    StateSingleAgent,
    require_single_agent_producer,
)
from incident_platform.experiments.storage.run_records import (
    NO_STATE_TO_SAVE,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_FAILURE_TIMEOUT,
    RUN_TIMED_OUT,
    SINGLE_AGENT_WITH_TOOLS,
    STATE_NOT_SAVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
    ArtifactRefs,
)
from incident_platform.experiments.storage.tool_run_records import (
    TOOL_RUN_DETAILS,
    CommonExecutionRecord,
    ObservedToolExecution,
)
from incident_platform.experiments.storage.tool_run_usage import common_usage
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_TIMED_OUT,
    InferenceResult,
    RunContext,
)
from incident_platform.inference.port import InferenceAdapter, InMemoryCallRecorder
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceStore,
)
from incident_platform.output.acceptance import ACCEPTANCE_FAILED
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.policy import ExecutionCounts
from incident_platform.output.reference_acceptance import CommonAcceptanceResult
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    CommonBasis,
    RawEvidenceScopeBasis,
)
from incident_platform.persistence.state_store import PostgresStore
from incident_platform.scenario.catalog import ValidatedCatalog, select_scenario_inputs
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext
from incident_platform.scenario.runner import _run_prepared_scenario
from incident_platform.scenario.scheduler import REPLAY_COMPLETED, EvidenceSender, ReplayConfig
from incident_platform.scenario.variants import generate_variant
from incident_platform.state.binding import bind_incident_state
from incident_platform.tools.application import ToolTurn
from incident_platform.tools.model import ToolExecution, tool_result_id
from incident_platform.tools.source_documents import SourceMaterial
from incident_platform.tools.source_updates import SourceToolUpdate
from incident_platform.tools.state_source_tools import StateToolApplication
from incident_platform.tools.tool_state import DurableToolStateSession
from incident_platform.tracing.model import (
    TOOL_RUN_TRACE_KIND,
    FinishedEvent,
    InputRef,
    ModelBenchmarkTrace,
    ReceiptClaim,
    SourceToolSettingsReference,
    SourceToolTrace,
    StateResult,
)
from incident_platform.tracing.session import TraceSession

RawApplicationFactory = Callable[[RunContext, IngestedRawEvidence, RawEvidenceScope], RawToolApplication]
StateApplicationFactory = Callable[[RunContext, DurableToolStateSession, TraceSession], Awaitable[StateToolApplication]]
EvidenceSenderWrapper = Callable[[RunContext, ScenarioDefinition, EvidenceSender], EvidenceSender]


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
    wrap_evidence_sender: EvidenceSenderWrapper | None = None

    def observe_ingestion(
        self, context: RunContext, source: ScenarioDefinition, sender: EvidenceSender,
    ) -> EvidenceSender:
        """Install an optional original-delivery observer before replay, never after it.

        The factory receives the store that accepted the reports. Failure is not replaced
        by an unobserved replay; source readers must independently check the
        resulting accepted store before using any saved observation.
        """
        return sender if self.wrap_evidence_sender is None else self.wrap_evidence_sender(context, source, sender)


@dataclass(frozen=True)
class CommonAttemptResult:
    record: SourceToolRunRecord
    execution: CommonExecutionRecord
    planned_scenario: ScenarioDefinition
    action_trace: SourceToolTrace
    ingestion_trace: SourceToolTrace
    stored_evidence: tuple[AnyEvidenceRecord, ...]
    inputs: dict[str, bytes]
    initial_saved_state_id: str | None
    state_receipt_ids: tuple[str, ...]
    observation_receipt_ids: tuple[str, ...]
    unconfirmed_source_read_id: str | None
    unconfirmed_state_change_id: str | None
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
            if not isinstance(basis, RawEvidenceScopeBasis) or basis.scope != self._raw:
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


def common_source(config: SourceToolRunSettings, environment: CommonAttemptEnvironment) -> ScenarioDefinition:
    case = config.scenario
    (seed,) = select_scenario_inputs(environment.catalog, ((case.scenario_id, case.scenario_input_id),))
    source = _copy_checked_scenario(generate_variant(copy_scenario_base(seed.base), case.evidence_variant).instance)
    check_tool_run_hashes(config, source, replay_origin=environment.replay_origin)
    return source


def common_trace(config: SourceToolRunSettings, context: RunContext, environment: CommonAttemptEnvironment,
                 retry: str | None) -> TraceSession:
    assert isinstance(config.config_hash, ToolRunConfigHash)
    return TraceSession(SourceToolTrace(
        schema_id=TOOL_RUN_TRACE_KIND, run_id=context.run_id,
        trace_id=context.trace_id, incident_id=context.incident_id,
        config=SourceToolSettingsReference(config_id=config.config_id, config_hash=config.config_hash),
        retry_of_run_id=retry, trace_status="open", limits=config.common_factors.resources.trace_limits,
        events=(),
    ), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)


def _receipt_ids(trace: SourceToolTrace | ModelBenchmarkTrace) -> tuple[str, ...]:
    return tuple(event.details.result.commitment.receipt_id for event in trace.events
                 if isinstance(event, FinishedEvent) and isinstance(event.details.result, StateResult)
                 and isinstance(event.details.result.commitment, ReceiptClaim))


async def run_common_attempt(
    config: SourceToolRunSettings, environment: CommonAttemptEnvironment,
    log: InMemoryCommonAttemptLog, *, retry_of_run_id: str | None = None,
) -> CommonAttemptResult:
    checked = SourceToolRunSettings.model_validate(config)
    specific = require_single_agent_producer(checked)
    common = checked.common_factors
    source = common_source(checked, environment)
    if checked.configuration == B2 and environment.store is None:
        raise BatchPreflightError("State-B2 requires an installed durable store")
    prior = [a for a in log.attempts if a.record.config_id == checked.config_id]
    if prior:
        if prior[-1].record.state_commit_status == STATE_SAVE_UNCONFIRMED:
            raise BatchPreflightError("Check the saved record to find out if the write took effect before retrying.")
        if (retry_of_run_id != prior[-1].record.run_id or len(prior) >= common.inference.retry.max_attempts
            or prior[-1].record.failure_class not in common.inference.retry.retry_on
            or any(a.record.config_hash != checked.config_hash
                   or check_and_encode_hash_input(a.planned_scenario.model_dump(mode="json", exclude_unset=True))
                   != check_and_encode_hash_input(source.model_dump(mode="json", exclude_unset=True)) for a in prior)):
            raise BatchPreflightError("retry differs from original checked attempt or its limits")
    elif retry_of_run_id is not None:
        raise BatchPreflightError("retry parent is unavailable")
    resources = SingleAgentResources(**common.resources.model_dump(mode="json"),
                                     prompt=specific.prompt, instructions=specific.instructions)
    trace: TraceSession
    ingestion: TraceSession
    raw_store = InMemoryEvidenceStore()
    ingestion_session: SavedEvidenceStateSession | None = None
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
        nonlocal ingestion_session, state_session, application, loop, raw_scope, evidence, ingestion_receipts
        sender: EvidenceIngestionService | SavedEvidenceStateSession
        if isinstance(specific, StateSingleAgent):
            assert environment.store is not None
            ingestion_session = SavedEvidenceStateSession.for_ingestion(
                specific.initial_state_declarations.build(
                    run_id=context.run_id, incident_id=context.incident_id
                ),
                store=environment.store,
                new_id=environment.new_id,
                created_at=lambda: _utc_text(environment.clock()),
                trace=ingestion,
            )
            await ingestion_session.initialize()
            sender = ingestion_session
        else:
            sender = EvidenceIngestionService(raw_store)
        seed = environment.catalog.find(source.scenario_id, source.scenario_input_id)
        assert seed is not None
        loaded = LoadedScenario(ScenarioRunContext(source.scenario_id, source.scenario_input_id,
            source.scenario_instance_id, source.evidence_variant, seed.path), source.events)
        watched_sender = environment.observe_ingestion(context, source, sender)
        progress.scenario = await _run_prepared_scenario(loaded, watched_sender,
            ReplayConfig(environment.replay_origin, "unpaced"), clock=environment.clock,
            monotonic=environment.monotonic, new_run_id=lambda: context.run_id)
        if progress.scenario.execution_status != REPLAY_COMPLETED:
            return finish(RUN_FAILED, ("scenario_failed", _scenario_failure(progress.scenario)))
        if rejected := _rejected_deliveries(progress.scenario):
            return finish(RUN_FAILED, ("scenario_failed", {"code": INGESTION_REJECTED_EVENTS, "events": rejected}))
        if ingestion_session is not None:
            assert environment.store is not None
            evidence = ingestion_session.history.stored_evidence_records
            ingestion_trace = ingestion.read_trace()
            assert isinstance(ingestion_trace, SourceToolTrace)
            ingestion_receipts = _receipt_ids(ingestion_trace)
            state_session = await DurableToolStateSession.recover(environment.store,
                saved_state_id=ingestion_session.saved_state_id,
                target=bind_incident_state(ingestion_session.current_state),
                receipt_ids=ingestion_receipts)
            application = await environment.state_application(context, state_session, trace)
        else:
            key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                selection_id=context.run_id, selection_policy_id=ALL_SAVED_EVIDENCE)
            evidence_source = IngestedRawEvidence(raw_store, key)
            raw_scope = bind_raw_evidence(key, evidence_source)
            evidence = tuple(item.record for item in raw_store.accepted if item.delivery.run_id == context.run_id)
            application = environment.raw_application(context, evidence_source, raw_scope)
        assert checked.configuration in (B1, B2)
        loop = CommonToolLoop(configuration=checked.configuration, context=context, resources=resources,
            model=common.model, settings=common.inference.settings.model_copy(update={"seed": checked.randomness.requested_seed}),
            acceptance_policy=common.acceptance, timeout_ms=common.inference.timeout_ms,
            adapter=environment.adapter_factory(), application=_SelectedApplication(application, raw_scope, state_session), trace=trace,
            recorder=_Recorder(), new_id=environment.new_id, clock=environment.clock, monotonic=environment.monotonic)
        progress.stage = "inference"
        result = await loop.run()
        if result.status != TOOL_LOOP_COMPLETED or result.acceptance is None:
            last_call = loop.results[-1] if loop.results else None
            if last_call is not None and last_call.status != CALL_COMPLETED:
                details = _call_error_details(last_call)
                if last_call.status == CALL_TIMED_OUT:
                    return finish(RUN_TIMED_OUT, (RUN_FAILURE_TIMEOUT, details))
                if last_call.status == CALL_PROVIDER_ERROR:
                    return finish(RUN_FAILED, ("provider_error", details))
                return finish(RUN_FAILED, ("inference_rejected", details))
            reason = result.reason or "tool-loop-failed"
            if reason == "invalid-semantic-payload":
                return finish(RUN_FAILED, ("invalid_output", {"stage": "semantic_payload", "reason": reason}))
            return finish(RUN_FAILED, ("runner_error", {"stage": "tools", "status": result.status, "reason": reason}))
        if result.acceptance.outcome == ACCEPTANCE_FAILED:
            return finish(RUN_FAILED, ("runner_error", {"stage": "acceptance", "status": ACCEPTANCE_FAILED,
                "reason": "acceptance-dependency-failure"}))
        finish_outcome = {ACCEPTED_RECOMMENDATION: FINAL_RECOMMENDATION, INFORMATION_REQUIRED: INFORMATION_REQUIRED,
                    HUMAN_HANDOFF: HUMAN_HANDOFF}.get(result.acceptance.outcome)
        if finish_outcome is None:
            return finish(RUN_FAILED, ("invalid_output", {"stage": "acceptance"}))
        return finish(RUN_COMPLETED, None, finish_outcome)

    def build(context: RunContext, progress: _Progress, calls: tuple[InferenceResult, ...],
              outcome: _Outcome) -> CommonAttemptResult:
        execution = CommonExecutionRecord(schema_id=TOOL_RUN_DETAILS,
            run_id=context.run_id, trace_id=context.trace_id, incident_id=context.incident_id,
            run_method=SINGLE_AGENT_WITH_TOOLS,
            tool_updates=application.tool_updates if isinstance(application, StateToolApplication) else (),
            scenario_run=_scenario_artifact(progress.scenario), requests=loop.requests if loop else (),
            calls=loop.results if loop else (), request_contexts=loop.request_contexts if loop else (),
            payload_scopes=loop.payload_scopes if loop else (), payload_adaptation=loop.payload_adaptation if loop else None,
            tools=tuple(ObservedToolExecution(action_id=t.action_id, status=t.status,
                result_ref=InputRef(input_id=tool_result_id(t.action_id), representation="tool_result")
                if t.result is not None else None, error_code=t.error_code, handler_invoked=t.handler_invoked)
                for t in loop.tools) if loop else (), acceptance=loop.acceptance_record if loop else None)
        action, input_trace = trace.read_trace(), ingestion.read_trace()
        assert isinstance(action, SourceToolTrace) and isinstance(input_trace, SourceToolTrace)
        basis: CommonBasis | None = RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=raw_scope) if raw_scope else None
        commitment = NO_STATE_TO_SAVE if checked.configuration == B1 else STATE_NOT_SAVED
        if ingestion_session is not None and state_session is None:
            commitment = STATE_SAVE_UNCONFIRMED
        receipts = ingestion_receipts
        if state_session is not None:
            if state_session.receipt_to_check is not None:
                commitment = STATE_SAVE_UNCONFIRMED
            else:
                basis = StateOutputBasis(kind="state", state=bind_incident_state(state_session.current_state))
                commitment = STATE_SAVED
                receipts = tuple(r.receipt_id for r in state_session.history.receipts)
        unconfirmed_source_read_id = application.unconfirmed_read_id if isinstance(application, StateToolApplication) else None
        if unconfirmed_source_read_id is not None:
            commitment, basis = "unresolved", None
        failure = outcome.failure
        last = execution.calls[-1] if execution.calls else None
        prefix = f"runs/{context.run_id}"
        record = SourceToolRunRecord.model_validate({"schema_id": TOOL_RUN,
            "run_id": context.run_id, "config_id": checked.config_id, "suite_id": checked.suite_id, "batch_id": checked.batch_id,
            "configuration": checked.configuration, "run_method": execution.run_method,
            "config_hash": checked.config_hash, "comparison_inputs_hash": checked.comparison_inputs_hash,
            "scenario_id": source.scenario_id, "scenario_input_id": source.scenario_input_id, "scenario_instance_id": source.scenario_instance_id,
            "evidence_variant": source.evidence_variant, "repetition_index": checked.repetition_index,
            "seed": effective_seed(last), "seed_support": seed_support(last), "trace_id": context.trace_id, "incident_id": context.incident_id,
            "started_at": outcome.started_at, "finished_at": outcome.finished_at, "duration_ms": outcome.duration_ms,
            "execution_status": outcome.status, "final_outcome": outcome.final_outcome,
            "failure_class": failure[0] if failure else None, "failure_details": failure[1] if failure else None,
            "retry_of_run_id": outcome.retry_of_run_id,
            "artifact_refs": ArtifactRefs(raw_output=f"{prefix}/raw-output.txt" if last and last.completion_text is not None else None,
                validated_output=f"{prefix}/output.json" if execution.acceptance and execution.acceptance.result.output else None,
                trace=f"{prefix}/trace.json"), "usage": common_usage(execution), "final_basis": basis, "state_commit_status": commitment})
        return CommonAttemptResult(record, execution, source, action, input_trace, evidence,
            loop.saved_inputs if loop else {},
            ingestion_session.saved_state_id if ingestion_session is not None else None, receipts,
            application.observation_receipt_ids if isinstance(application, StateToolApplication) else (), unconfirmed_source_read_id,
            state_session.receipt_to_check if state_session is not None else None,
            application.source_material if application is not None else ())

    incident = "inc-" + hash_bytes(f"{checked.suite_id}/{checked.batch_id}/{checked.config_id}".encode())[:24]
    return await run_attempt_lifecycle(environment, incident_id=incident, reserve=log.reserve, add=log.add,
        build=build, prepare=prepare, execute=execute, retry_of_run_id=retry_of_run_id)
