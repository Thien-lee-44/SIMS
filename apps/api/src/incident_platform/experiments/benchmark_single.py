"""Actual single-agent adapter for the shared neutral benchmark attempt lifecycle."""

import asyncio
from collections.abc import Awaitable, Callable
from hashlib import sha256

from incident_platform.contracts.raw_evidence import (
    RawEvidenceScope,
    RawSelectionKey,
    bind_raw_evidence,
)
from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.experiments.b2_durable import DurableB2StateSession
from incident_platform.experiments.benchmark_config import (
    ExperimentConfigV6,
    SingleAgentConfigurationV6,
)
from incident_platform.experiments.benchmark_plan import PendingBenchmarkAttempt
from incident_platform.experiments.common_execution_record import ObservedToolExecution
from incident_platform.experiments.common_recovery import CommonRecoveryRecord
from incident_platform.experiments.common_runner import (
    CommonAttemptEnvironment,
    _Recorder,
    _SelectedApplication,
)
from incident_platform.experiments.common_verified_execution import (
    CommonExecutionRecordV2,
    RequestPayloadScope,
)
from incident_platform.experiments.neutral_tool_loop import NeutralToolLoop
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls, PendingCallCapture
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.raw_ingestion import IngestedRawEvidence
from incident_platform.experiments.raw_tool_application import RawToolApplication
from incident_platform.experiments.runner import _scenario_artifact
from incident_platform.experiments.state_tool_application import StateToolApplication
from incident_platform.experiments.tool_loop import ToolLoopResult
from incident_platform.experiments.tool_state import DurableToolStateSession
from incident_platform.inference.model import RunContext
from incident_platform.ingestion.service import InMemoryEvidenceCanonicalStore
from incident_platform.scenario.runner import ScenarioRunRecord
from incident_platform.state.binding import bind_incident_state
from incident_platform.tracing.model import InputRef, TraceRecordV6
from incident_platform.tracing.session import TraceSession


class NeutralSingleAttempt:
    """No accepted-result importer: requests/results come only from the real loop."""

    def __init__(self, config: ExperimentConfigV6, environment: CommonAttemptEnvironment,
        context: RunContext, reservation: ReservedAttempt, trace: TraceSession, ingestion: TraceSession,
        publish: Callable[[PendingBenchmarkAttempt], Awaitable[None]],
    ) -> None:
        if not isinstance(config.configuration_specific, SingleAgentConfigurationV6):
            raise TypeError("actual single-agent configuration required")
        self.config, self.environment, self.context = config, environment, context
        self.reservation, self.trace, self.ingestion, self.publish = reservation, trace, ingestion, publish
        self.builder: DurableB2StateSession | None = None
        self.state: DurableToolStateSession | None = None
        self.application: RawToolApplication | StateToolApplication | None = None
        self.loop: NeutralToolLoop | None = None
        self.calls: tuple[PendingCallCapture, ...] = ()
        self._calls_owner: OwnedCommonCalls | None = None
        self.raw_scope: RawEvidenceScope | None = None
        self.evidence: tuple[AnyEvidenceRecord, ...] = ()
        self.scenario: ScenarioRunRecord | None = None
        self.ingestion_receipts: tuple[str, ...] = ()
        self._confirmed_state_receipts: tuple[str, ...] = ()

    def is_settled(self) -> bool:
        return ((self._calls_owner is None or self._calls_owner.publication_settled)
            and (self.state is None or self.state.pending_receipt is None)
            and (not isinstance(self.application, StateToolApplication)
                 or self.application.pending_observation_receipt is None))

    def execution(self) -> CommonExecutionRecordV2:
        loop = self.loop
        adaptation = loop.payload_adaptation if loop else None
        planning = next((call.call_id for call in (loop.results if loop else ())
            if adaptation is not None and call.completion_text == adaptation.raw_payload and not call.tool_requests), None)
        scopes = tuple(RequestPayloadScope(call_id=request.call_id, scope=scope)
            for request, scope in zip(loop.requests, loop.payload_scopes, strict=True)) if loop else ()
        # A request is first visible to the loop before its original reservation
        # is published; retaining it here requires the actual owned call prefix.
        selected = {capture.request.call_id for capture in self.calls}
        scopes = tuple(item for item in scopes if item.call_id in selected)
        return CommonExecutionRecordV2(schema_id="common_execution", schema_version="2.0.0",
            run_id=self.context.run_id, trace_id=self.context.trace_id, incident_id=self.context.incident_id,
            adapter_id="owned-neutral-single-agent", adapter_version="1.0.0",
            scenario_run=_scenario_artifact(self.scenario), call_prefix=self.calls, payload_scopes=scopes,
            planning_call_id=planning, payload_adaptation=adaptation,
            candidate=adaptation.output if adaptation else None,
            verifier_call_id=loop.verifier_request.call_id if loop and loop.verifier_request and loop.verifier_request.call_id in selected else None,
            acceptance=loop.acceptance_record if loop else None,
            tools=tuple(ObservedToolExecution(action_id=tool.action_id, status=tool.status,
                result_ref=InputRef(input_id="tool-result-" + sha256(tool.action_id.encode()).hexdigest(), representation="tool_result") if tool.result is not None else None,
                error_code=tool.error_code, handler_invoked=tool.handler_invoked) for tool in loop.tools) if loop else (),
            tool_updates=self.application.tool_updates if isinstance(self.application, StateToolApplication) else (),
            role_execution=None, role_events=())

    def retained_inputs(self) -> dict[str, bytes]:
        selected = {capture.request.call_id + ":inference_request" for capture in self.calls}
        return {key: value for key, value in (self.loop.retained_inputs.items() if self.loop else ())
                if not key.endswith(":inference_request") or key in selected}

    def recovery(self) -> CommonRecoveryRecord:
        state_app = self.application if isinstance(self.application, StateToolApplication) else None
        if self.state is not None and self.state.pending_receipt is None:
            self._confirmed_state_receipts = tuple(receipt.receipt_id for receipt in self.state.history.receipts)

        return CommonRecoveryRecord(schema_id="common_recovery", schema_version="1.0.0",
            run_id=self.context.run_id, incident_id=self.context.incident_id,
            canonical_evidence=tuple(dump_evidence(value) for value in self.evidence),
            initial_snapshot_id=self.builder.snapshot_id if self.builder else None,
            state_receipt_ids=self._confirmed_state_receipts if self.state else self.ingestion_receipts,
            observation_receipt_ids=state_app.observation_receipt_ids if state_app else (),
            pending_observation_receipt=state_app.pending_observation_receipt if state_app else None,
            pending_state_receipt=self.state.pending_receipt if self.state else None,
            input_keys=tuple(self.retained_inputs()),
            source_material=self.application.source_material if self.application else ())

    def snapshot(self) -> PendingBenchmarkAttempt:
        action, ingestion = self.trace.snapshot(), self.ingestion.snapshot()
        assert isinstance(action, TraceRecordV6) and isinstance(ingestion, TraceRecordV6)
        return PendingBenchmarkAttempt(reservation=self.reservation, execution=self.execution(),
            action_trace=action, ingestion_trace=ingestion, recovery=self.recovery(),
            inputs={key: value.decode() for key, value in self.retained_inputs().items()},
            terminal_actions=())

    async def execute(self, *, builder: DurableB2StateSession | None,
                      raw_store: InMemoryEvidenceCanonicalStore, ingestion_receipts: tuple[str, ...]) -> ToolLoopResult:
        self.builder, self.ingestion_receipts = builder, ingestion_receipts
        self._confirmed_state_receipts = ingestion_receipts
        environment, context, common = self.environment, self.context, self.config.common_factors
        specific = self.config.configuration_specific
        assert isinstance(specific, SingleAgentConfigurationV6)
        if builder is not None:
            assert environment.store is not None
            self.evidence = builder.history.canonical_evidence_records
            self.state = await DurableToolStateSession.recover(environment.store,
                snapshot_id=builder.snapshot_id, target=bind_incident_state(builder.current_state), receipt_ids=ingestion_receipts)
            self.application = await environment.state_application(context, self.state, self.trace)
        else:
            key = RawSelectionKey(run_id=context.run_id, incident_id=context.incident_id,
                selection_id=context.run_id, selection_policy_id="complete-canonical-ingestion", selection_policy_version="1.0.0")
            owner = IngestedRawEvidence(raw_store, key)
            self.raw_scope = bind_raw_evidence(key, owner)
            self.evidence = tuple(value.record for value in raw_store.accepted if value.delivery.run_id == context.run_id)
            self.application = environment.raw_application(context, owner, self.raw_scope)

        async def publish_calls(prefix: tuple[PendingCallCapture, ...]) -> None:
            self.calls = prefix
            await self.publish(self.snapshot())

        adapter = environment.adapter_factory()
        calls = OwnedCommonCalls(adapter=adapter, limits=common.inference.limits,
            max_calls=common.resources.max_calls, trace=self.trace, publish=publish_calls,
            clock=environment.clock, monotonic=environment.monotonic)
        self._calls_owner = calls
        assert self.config.configuration in {"B1", "B2"}
        self.loop = NeutralToolLoop(configuration="B1" if self.config.configuration == "B1" else "B2", context=context,
            resources=specific.resources, model=common.model,
            settings=common.inference.settings.model_copy(update={"seed": self.config.randomness.requested_seed}),
            acceptance_policy=common.acceptance, timeout_ms=common.inference.timeout_ms, adapter=adapter,
            application=_SelectedApplication(self.application, self.raw_scope, self.state), trace=self.trace,
            recorder=_Recorder(), new_id=environment.new_id, clock=environment.clock,
            monotonic=environment.monotonic, owned_calls=calls, verifier=common.verifier)
        try:
            result = await self.loop.run()
        except (Exception, asyncio.CancelledError) as original:
            self.calls = calls.prefix
            try:
                await self.publish(self.snapshot())
            except (Exception, asyncio.CancelledError) as publication:  # noqa: BLE001 - retain original failure
                original.add_note("original benchmark failure publication unresolved: " + type(publication).__name__)
            raise
        finally:
            # The actual immutable owner prefix includes a result even when the
            # downstream recorder/publication failed. Never synthesize success.
            self.calls = calls.prefix
        await self.publish(self.snapshot())
        return result
