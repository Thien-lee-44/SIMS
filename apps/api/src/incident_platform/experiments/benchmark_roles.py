"""Neutral fixed-role journal capture over the shared scheduler, not another runner."""

from collections.abc import Awaitable, Callable

from pydantic import JsonValue

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.experiments.benchmark_state_history import uncertain_state_outcome
from incident_platform.experiments.common_execution_record import ObservedToolExecution
from incident_platform.experiments.common_verified_execution import (
    CommonExecutionRecordV2,
    RequestPayloadScope,
)
from incident_platform.experiments.owned_common_calls import PendingCallCapture
from incident_platform.experiments.source_material import SourceMaterialCapture
from incident_platform.inference.model import InferenceResult
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.common_acceptance import CommonAcceptanceResult
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
)
from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer
from incident_platform.persistence.neutral_role_records import (
    NeutralAcceptanceObserved,
    NeutralRoleEvent,
    NeutralRoleExecution,
    NeutralRoleProfile,
)
from incident_platform.persistence.observations import SourceObservationStore, _known
from incident_platform.persistence.role_execution_records import AcceptanceObserved, exact_bytes
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_producer import RoleSourceSelectionFactory
from incident_platform.persistence.role_tool_records import SourceToolObserved, ToolCallObserved
from incident_platform.persistence.transaction import read_transaction
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import (
    AgentActor,
    AvailableInput,
    FinishedEvent,
    InputRef,
    RoleOperation,
    RoleRef,
    RoleResult,
    StateBasis,
    ToolResult,
    UnavailableInput,
)
from incident_platform.tracing.session import ActionHandle, TraceSession


def role_execution_record(history: ToolEpisodeHistory, scenario: dict[str, JsonValue]) -> CommonExecutionRecordV2:
    if not isinstance(history.execution, NeutralRoleExecution):
        raise TypeError("exact neutral role4 journal required")
    calls = []
    tools = []
    scopes = []
    verifier = None
    for event in history.events:
        observed = event.observation
        if isinstance(observed, FiveRoleCallReserved):
            request = observed.request
            role = next(role for role in history.execution.profile.roles if role.role_id == request.context.role)
            scope = InferenceTraceScope(actor=AgentActor(kind="agent", agent_id="owned-role-" + role.role_id,
                role=RoleRef(role_id=role.role_id, role_version=role.version)),
                basis=StateBasis(kind="incident_state", state=observed.material.selection.state),
                request_input=AvailableInput(status="available", reference=InputRef(input_id=request.call_id, representation="inference_request")),
                parent_action_id=None, retry_of_action_id=None)
            calls.append(PendingCallCapture(request=request, scope=scope, result=None))
            scopes.append(RequestPayloadScope(call_id=request.call_id, scope=observed.payload_scope))
            if request.context.role == "verification":
                verifier = request.call_id
        elif isinstance(observed, ToolCallObserved):
            if not calls or calls[-1].request.call_id != observed.result.call_id:
                raise ValueError("observed role call has no original reservation")
            calls[-1] = calls[-1].model_copy(update={"result": observed.result})
        elif isinstance(observed, SourceToolObserved):
            references = [event.details.result.output.reference for event in observed.events
                if isinstance(event, FinishedEvent) and isinstance(event.details.result, ToolResult)
                and isinstance(event.details.result.output, AvailableInput)]
            tools.append(ObservedToolExecution(action_id=observed.action_id, status=observed.status,
                result_ref=references[0] if len(references) == 1 else None,
                error_code=observed.error_code, handler_invoked=observed.handler_invoked))
    completion = history.completion
    if completion is not None and not isinstance(completion, NeutralAcceptanceObserved):
        raise ValueError("neutral completion must retain its actual full common acceptance")
    return CommonExecutionRecordV2(schema_id="common_execution", schema_version="2.0.0",
        run_id=history.execution.initial_basis.run_id, trace_id=history.execution.trace_id,
        incident_id=history.execution.initial_basis.incident_id, adapter_id="owned-neutral-fixed-roles",
        adapter_version="1.0.0", scenario_run=scenario, call_prefix=tuple(calls), payload_scopes=tuple(scopes),
        planning_call_id=history.acceptance.planning_call_id if history.acceptance else None,
        payload_adaptation=None, candidate=history.acceptance.candidate if history.acceptance else None,
        verifier_call_id=verifier, acceptance=completion.original_acceptance if completion else None,
        tools=tuple(tools), tool_updates=(), role_execution=history.execution,
        role_events=tuple(NeutralRoleEvent.model_validate(event) for event in history.events))


class BenchmarkRoleProducer(OwnedNeutralRoleProducer):
    """Publish real committed journal observations, then recheck fresh source ownership."""

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"_store", "_adapter", "_new_call_id", "_source_factory", "_trace", "_publish_history"} and hasattr(self, name):
            raise PersistenceError("BENCHMARK_ROLE_INSTALLATION", "actual installed role dependencies cannot be replaced")
        super().__setattr__(name, value)

    def __init__(self, sources: SourceObservationStore, *, owner_id: str,
                 profile: NeutralRoleProfile, adapter: InferenceAdapter,
                 new_call_id: Callable[[], str], clock: Callable[[], str],
                 source_factory: RoleSourceSelectionFactory, trace: TraceSession,
                 publish_history: Callable[[ToolEpisodeHistory], Awaitable[None]]) -> None:
        super().__init__(sources, owner_id=owner_id, profile=profile, adapter=adapter,
                         new_call_id=new_call_id, clock=clock, source_factory=source_factory, trace=trace)
        self._publish_history = publish_history
        self.material_capture = SourceMaterialCapture()
        self._unsettled: set[str] = set()
        self.pending_state_receipt: str | None = None
        self._role_action: ActionHandle | None = None

    def _begin_role_action(self, history: ToolEpisodeHistory) -> None:
        if self._role_action is not None or not history.admissions:
            raise PersistenceError("BENCHMARK_ROLE_TRACE", "one actual fixed-role action must be active")
        role = history.execution.profile.roles[history.admissions[-1].ordinal]
        actor = AgentActor(
            kind="agent",
            agent_id="owned-role-" + role.role_id,
            role=RoleRef(role_id=role.role_id, role_version=role.version),
        )
        assert actor.role is not None
        self._role_action = self._trace.begin(
            actor=actor,
            basis=StateBasis(kind="incident_state", state=history.basis),
            operation=RoleOperation(
                kind="role_action",
                role=actor.role,
                agent_id=actor.agent_id,
            ),
        )

    def _finish_role_action(self) -> None:
        if self._role_action is None:
            raise PersistenceError("BENCHMARK_ROLE_TRACE", "actual fixed-role action was not started")
        handle = self._role_action
        self._trace.finish(
            handle,
            status="succeeded",
            result=RoleResult(
                kind="role_action",
                observation="available",
                result_input=UnavailableInput(status="unavailable", reason="not-retained"),
            ),
        )
        self._role_action = None

    def reject_invalid_role_action(self) -> None:
        """Close a definitively rejected original role proposal, never an uncertain commit."""
        if self._role_action is None:
            raise PersistenceError("BENCHMARK_ROLE_TRACE", "actual role action is unavailable")
        self._trace.finish(
            self._role_action,
            status="rejected",
            result=RoleResult(
                kind="role_action",
                observation="available",
                result_input=UnavailableInput(status="unavailable", reason="not-retained"),
            ),
        )
        self._role_action = None

    def is_settled(self, execution_id: str) -> bool:
        """Readable observations do not acknowledge this installed owner's publication."""
        return execution_id not in self._unsettled and self.pending_state_receipt is None

    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory:
        if execution_id in self._unsettled:
            raise PersistenceError("BENCHMARK_ROLE_UNRESOLVED", "owned episode publication remains unresolved")
        self._unsettled.add(execution_id)
        result = await super().admit_next(execution_id)
        self._unsettled.remove(execution_id)
        self._begin_role_action(result)
        return result

    async def invoke(self, execution_id: str) -> InferenceResult:
        if execution_id in self._unsettled:
            raise PersistenceError("BENCHMARK_ROLE_UNRESOLVED", "owned original call remains unresolved")
        self._unsettled.add(execution_id)
        result = await super().invoke(execution_id)
        self._unsettled.remove(execution_id)
        return result

    def _restore_trace(self, history: ToolEpisodeHistory) -> None:
        observed = tuple(
            event
            for entry in history.events
            if isinstance(entry.observation, ToolCallObserved | SourceToolObserved)
            for event in entry.observation.events
        )
        actual = self._trace.snapshot().events
        owned_actual = tuple(
            event
            for event in actual
            if not isinstance(event.details.operation, RoleOperation)
        )
        if not actual and observed:
            self._trace.restore_completed_prefix(observed)
        elif owned_actual != observed:
            raise PersistenceError(
                "OWNED_TOOL_TRACE",
                "actual observer prefix differs from owned execution",
            )

    async def commit_tool(self, execution_id: str, call_id: str) -> ToolEpisodeHistory:
        actual = await self.inspect_structure(execution_id)
        if actual.tool_reserved is None or actual.tool_reserved.call_id != call_id:
            raise PersistenceError("OWNED_TOOL_CALL", "actual owned source command selector required")
        self.pending_state_receipt = actual.tool_reserved.command_id
        try:
            result = await super().commit_tool(execution_id, call_id)
        except BaseException as original:
            if uncertain_state_outcome(original):
                self._unsettled.add(execution_id)
            else:
                self.pending_state_receipt = None
            raise
        self.pending_state_receipt = None
        return result

    async def consume(self, execution_id: str, call_id: str, command_id: str) -> ToolEpisodeHistory:
        result = await super().consume(execution_id, call_id, command_id)
        self._finish_role_action()
        return result

    async def _complete(self, execution_id: str, entry: CommonAcceptanceStarted,
                        result: CommonAcceptanceResult) -> AcceptanceObserved:
        if execution_id in self._unsettled:
            raise PersistenceError("BENCHMARK_ROLE_UNRESOLVED", "unknown publication is not a failed semantic judgment")
        completed = await super()._complete(execution_id, entry, result)
        self._finish_role_action()
        return completed

    async def _publish_owned_history(self, history: ToolEpisodeHistory) -> None:
        await self._publish_history(history)
        self._check()
        # The awaited filesystem publication may run arbitrary installed callbacks.
        # Re-resolve actual current State and source bytes before original dispatch.
        async with read_transaction(self._store.sources.engine) as connection:
            current = await self._store.load(connection, history.execution.execution_id, lock=False)
            if current.last_hash != history.last_hash:
                raise PersistenceError("BENCHMARK_ROLE_PROGRESS", "owned journal changed during publication")
            if history.reservation is not None and history.result is None:
                request = history.reservation.request
                state = await self._store.active(connection, history.basis, lock=False)
                ids = history.reservation.source_receipt_ids
                session, material, _ = await self._store.material(connection, state, ids, request.context)
                if exact_bytes(material) != exact_bytes(history.reservation.material):
                    raise PersistenceError("BENCHMARK_ROLE_SOURCE_DRIFT", "current sources differ after publication")
                await self._selectors(connection, history, state, ids, lock=False)
                # Retain bytes actually read from installed canonical owners. These
                # verification reads are unavailable measurements, not extra tools.
                if ids:
                    view = await self._store.sources.load_verified_view_on(connection, ids, history.basis, position="current")
                    for receipt_id in ids:
                        receipt = await _known(connection, receipt_id)
                        if receipt is None:
                            raise PersistenceError("BENCHMARK_ROLE_SOURCE", "owned receipt disappeared")
                        artifact = receipt.artifact
                        if isinstance(artifact, SopEvaluation):
                            for reference in artifact.input.sop_sources:
                                expected = type(reference).model_validate(source_snapshot(reference))
                                raw = session.source_reader.sop_json(type(reference).model_validate(source_snapshot(expected)))
                                self.material_capture.record("sop_definition", expected, raw)
                        snapshots = artifact.input.dt_snapshots if isinstance(artifact, SopEvaluation) else (artifact.query.snapshot,)
                        for snapshot_ref in snapshots:
                            expected_snapshot = type(snapshot_ref).model_validate(source_snapshot(snapshot_ref))
                            raw = view.evaluation_owner.load_snapshot(type(snapshot_ref).model_validate(source_snapshot(expected_snapshot)))
                            self.material_capture.record("dt_snapshot", expected_snapshot, raw)
                # Source-owner reads above are callbacks as well, so their original
                # selection must still agree before the invocation is released.
                _, final, _ = await self._store.material(connection, state, ids, request.context)
                if exact_bytes(final) != exact_bytes(material):
                    raise PersistenceError("BENCHMARK_ROLE_SOURCE_DRIFT", "archive source reads changed selected material")
            self._check()
        # The callback-bearing snapshot cannot observe an independently committed
        # head/journal advance. Reopen a fresh snapshot after every callback; this
        # ownership-only pass deliberately never re-enters source/material owners.
        async with read_transaction(self._store.sources.engine) as connection:
            current = await self._store.load_owned(connection, history.execution.execution_id, lock=False)
            if current.last_hash != history.last_hash:
                raise PersistenceError("BENCHMARK_ROLE_PROGRESS", "owned journal changed during source validation")
            if history.reservation is not None and history.result is None:
                await self._store.active(connection, history.basis, lock=False)
            self._check()
