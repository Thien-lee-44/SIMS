"""Send model calls and record the tools and sources they use."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Protocol, Self

from pydantic import BaseModel, model_validator

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.experiments.runs.call_history import ModelCallRecord, ModelCallRunner
from incident_platform.inference.model import (
    CALL_COMPLETED,
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    PositiveInt,
    RunContext,
    ToolDeclaration,
)
from incident_platform.output.full_model import FullRecord
from incident_platform.output.reference_output import CommonBasis, RawEvidenceScopeBasis
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import (
    TOOL_CALL_SUCCEEDED,
    CancelledToolExecution,
    ToolExecution,
    ToolLimits,
    ToolScope,
    tool_result_id,
)
from incident_platform.tools.source_settings import SourceToolSettings
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import InputRef, RawEvidenceBasis, StateBasis, ToolPolicy
from incident_platform.tracing.session import TraceSession


def _bytes(value: BaseModel) -> bytes:
    return write_stable_json(value.model_dump(mode="json"))


class ObservedCallResources(FullRecord):
    """Nested effective resources; not an independently serialized experiment schema."""

    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    max_calls: PositiveInt
    source_profile: SourceToolSettings
    tools: tuple[SavedToolDefinition, ...]
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt

    @model_validator(mode="after")
    def _check_timeouts_and_tools(self) -> Self:
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("observed call timeout exceeds installed model call limits")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("observed tool timeout exceeds installed tool limits")
        names = tuple(tool.declaration.name for tool in self.tools)
        if names != tuple(sorted(set(names))):
            raise ValueError("tool names must be unique and in order")
        return self


class RunSourceAccess(Protocol):
    """Check source access and read records for a run."""

    context: RunContext

    @property
    def registry(self) -> ToolRegistry: ...

    @property
    def basis(self) -> CommonBasis: ...

    @property
    def evidence_sources(self) -> tuple[EvidenceSourceRef, ...]: ...

    @property
    def source_profile(self) -> SourceToolSettings: ...

    @property
    def delivered_receipt_ids(self) -> tuple[str, ...]: ...

    async def verify_basis(
        self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...],
    ) -> object: ...

    async def verify_receipt(self, receipt_id: str) -> object: ...

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool: ...

    async def consume(self, execution: ToolExecution) -> None: ...


class CaseModelCalls:
    """Run model and tool calls using the saved request and source rules.

    An uncertain tool/receipt outcome blocks this instance. It has no reset or
    imported-prefix constructor. Recover with the services that saved the call and source records.
    """

    def __init__(
        self, *, resources: ObservedCallResources, calls: ModelCallRunner,
        sources: RunSourceAccess, trace: TraceSession,
        publish_sources: Callable[[], Awaitable[None]],
    ) -> None:
        self._resources = ObservedCallResources.model_validate(copy_source_values(resources))
        self._calls, self._sources, self._trace = calls, sources, trace
        self._publish_sources = publish_sources
        self._issued: set[str] = set()
        self._selections: dict[str, tuple[bytes, tuple[bytes, ...], tuple[str, ...]]] = {}
        self._consumed: set[str] = set()
        self._tools: list[ToolExecution | CancelledToolExecution] = []
        self._inputs: dict[str, bytes] = {}
        self._call_waiting_for_tools: str | None = None
        self._blocked = False
        self._busy = False
        self._require_installation()

    def _require_installation(self) -> None:
        selected = self._resources
        self._calls.require_installation(
            limits=selected.limits, max_calls=selected.max_calls,
            provider=selected.model.provider, trace=self._trace,
        )
        if _bytes(self._sources.source_profile) != _bytes(selected.source_profile):
            raise ValueError("actual observed source profile differs from installed resources")
        ctx = self._sources.context
        if (ctx.run_id, ctx.trace_id, ctx.incident_id) != self._trace.context_ids:
            raise ValueError("The source reader and trace do not agree on the run, incident or trace ID.")
        for expected in selected.tools:
            actual = self._sources.registry.resolve(expected.declaration)
            if actual is None or SavedToolDefinition(
                declaration=actual.declaration, input_contract=actual.input_contract,
                output_contract=actual.output_contract, effects=actual.effects,
            ) != expected:
                raise ValueError("the installed tools do not match the saved tool list")

    def _enter(self) -> None:
        if self._blocked or self._busy:
            raise ValueError("A model call or source read is in progress or has an unknown result.")
        self._require_installation()
        self._calls.require_settled()
        self._busy = True

    async def _verify_sources(self) -> None:
        self._require_installation()
        basis = self._sources.basis
        evidence = self._sources.evidence_sources
        receipts = self._sources.delivered_receipt_ids
        await self._sources.verify_basis(basis, evidence)
        for receipt_id in receipts:
            await self._sources.verify_receipt(receipt_id)
        if (basis != self._sources.basis or evidence != self._sources.evidence_sources
                or receipts != self._sources.delivered_receipt_ids):
            raise ValueError("observed source selection changed during source verification")

    def _selection(self) -> tuple[bytes, tuple[bytes, ...], tuple[str, ...]]:
        return (_bytes(self._sources.basis),
                tuple(_bytes(value) for value in self._sources.evidence_sources),
                self._sources.delivered_receipt_ids)

    async def _check_installed_settings(
        self, original: tuple[bytes, tuple[bytes, ...], tuple[str, ...]],
    ) -> None:
        if self._selection() != original:
            raise ValueError("original observed source selection is no longer current")
        await self._verify_sources()
        if self._selection() != original:
            raise ValueError("original observed source selection changed during verification")

    def _check_request(self, request: InferenceRequest, scope: InferenceTraceScope) -> None:
        selected, basis = self._resources, self._sources.basis
        context = request.context
        version = None if isinstance(basis, RawEvidenceScopeBasis) else basis.state.state_version
        if (context.run_id, context.trace_id, context.incident_id) != self._trace.context_ids:
            raise ValueError("observed request differs from original run identities")
        if context.state_version != version:
            raise ValueError("observed request differs from actual source State basis")
        if isinstance(basis, RawEvidenceScopeBasis):
            if not isinstance(scope.basis, RawEvidenceBasis):
                raise ValueError("raw observed source cannot be presented as State")
        elif not isinstance(scope.basis, StateBasis) or scope.basis.state != basis.state:
            raise ValueError("observed trace basis differs from actual State source")
        if (request.model != selected.model or request.settings != selected.settings
                or request.timeout_ms != selected.timeout_ms):
            raise ValueError("the request changed the required model, settings or time limit")
        allowed = tuple(tool.declaration for tool in selected.tools)
        if any(tool not in allowed for tool in request.allowed_tools):
            raise ValueError("the request names a tool outside the approved list")

    @property
    def prefix(self) -> tuple[ModelCallRecord, ...]:
        return self._calls.prefix

    @property
    def resources(self) -> ObservedCallResources:
        return ObservedCallResources.model_validate(copy_source_values(self._resources))

    @property
    def saved_inputs(self) -> dict[str, bytes]:
        return dict(self._inputs)

    @property
    def tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return tuple(
            replace(value, result=type(value.result).model_validate(copy_source_values(value.result)))
            if isinstance(value, ToolExecution) and value.result is not None else replace(value)
            for value in self._tools
        )

    @property
    def settled(self) -> bool:
        return (not self._blocked and not self._busy and self._call_waiting_for_tools is None
                and self._calls.publication_settled)

    def timeout_tail_published(self, call_id: str) -> bool:
        """Acknowledge original result evidence without opening the blocked store."""
        return (not self._blocked and not self._busy and self._call_waiting_for_tools is None
                and self._calls.result_publication_acknowledged(call_id))

    def require_current_sources(self, sources: RunSourceAccess) -> None:
        if sources is not self._sources or not self.settled:
            raise ValueError("The original source record is missing or its result is not confirmed.")
        self._require_installation()
        self._calls.require_settled()

    async def verify_call_selection(self, call_id: str) -> None:
        if call_id not in self._issued:
            raise ValueError("original observed request is unavailable")
        await self._check_installed_settings(self._selections[call_id])

    async def rebind_sources(
        self, sources: RunSourceAccess, *,
        verify_transition: Callable[[StateBinding, StateBinding], Awaitable[None]],
    ) -> None:
        """Continue after the role store commits the update. Keep the current model and tool budgets.

        The installed role store verifies the original commit receipt chain and
        current incident state. Use the app's state reader.
        Earlier source observations keep their old basis in original archives;
        they are not silently promoted to observations of the new State.
        """
        self._enter()
        try:
            if self._call_waiting_for_tools is not None:
                raise ValueError("cannot rebind sources with unconsumed original tool requests")
            before, after = self._sources.basis, sources.basis
            if isinstance(before, RawEvidenceScopeBasis) or isinstance(after, RawEvidenceScopeBasis):
                raise ValueError("B1 cannot switch its source reader to an incident state.")
            if (before.state.run_id, before.state.incident_id) != (after.state.run_id, after.state.incident_id):
                raise ValueError("The new source reader points to a different run or incident.")
            if after.state.state_version <= before.state.state_version:
                raise ValueError("observed source rebinding requires a strictly advanced original State")
            if (sources.context.run_id, sources.context.trace_id, sources.context.incident_id) != self._trace.context_ids:
                raise ValueError("The new source reader points to a different trace.")
            if (sources.evidence_sources != self._sources.evidence_sources
                    or sources.source_profile != self._resources.source_profile
                    or sources.delivered_receipt_ids):
                raise ValueError("the update changed the evidence, allowed sources or earlier source read records")
            self._blocked = True
            await verify_transition(before.state, after.state)
            await sources.verify_basis(after, sources.evidence_sources)
            self._sources = sources
            self._require_installation()
            await self._publish_sources()
            self._blocked = False
        finally:
            self._busy = False

    def result_for(self, call_id: str) -> object | None:
        if call_id not in self._issued:
            return None
        return next((call_record.result for call_record in self._calls.prefix
                     if call_record.request.call_id == call_id), None)

    async def invoke(
        self, request: InferenceRequest, *, scope: InferenceTraceScope,
    ) -> InferenceResult:
        self._enter()
        try:
            if self._call_waiting_for_tools is not None:
                raise ValueError("original tool requests have not been consumed")
            request = InferenceRequest.model_validate(copy_source_values(request))
            scope = InferenceTraceScope.model_validate(copy_source_values(scope))
            self._check_request(request, scope)
            if request.call_id in self._issued:
                raise ValueError("original observed call cannot repeat")
            self._issued.add(request.call_id)
            selection = self._selection()
            self._selections[request.call_id] = selection
            self._inputs[request.call_id + ":inference_request"] = _bytes(request)

            async def current() -> None:
                await self._check_installed_settings(selection)

            result = await self._calls.invoke(request, scope=scope, verify_current=current)
            if result.tool_requests:
                self._call_waiting_for_tools = request.call_id
            return result
        finally:
            self._busy = False

    async def decline_tool_requests(self, *, call_id: str) -> None:
        """Settle a rejected request before dispatch without recording a tool execution."""
        self._enter()
        try:
            if call_id != self._call_waiting_for_tools or call_id in self._consumed:
                raise ValueError("no unconsumed original observed tool request for this call")
            call_record = next(item for item in self._calls.prefix if item.request.call_id == call_id)
            if call_record.result is None or call_record.result.status != CALL_COMPLETED or not call_record.result.tool_requests:
                raise ValueError("tool refusal requires original completed inference with tool requests")
            self._check_request(call_record.request, call_record.scope)
            await self._check_installed_settings(self._selections[call_id])
            self._consumed.add(call_id)
            self._call_waiting_for_tools = None
        finally:
            self._busy = False

    async def consume_tools(self, *, call_id: str) -> tuple[ToolExecution, ...]:
        self._enter()
        try:
            if call_id != self._call_waiting_for_tools or call_id in self._consumed:
                raise ValueError("no unconsumed original observed tool request for this call")
            call_record = next(item for item in self._calls.prefix if item.request.call_id == call_id)
            result = call_record.result
            if result is None or result.status != CALL_COMPLETED:
                raise ValueError("source dispatch requires original completed inference")
            if (len(result.tool_requests) != 1
                    or len(self._tools) >= self._resources.tool_limits.max_attempts):
                raise ValueError("the source tool call exceeds the call or run limit")
            self._check_request(call_record.request, call_record.scope)
            selection = self._selections[call_id]
            await self._check_installed_settings(selection)
            self._consumed.add(call_id)
            executor = ToolExecutor(
                self._sources.registry,
                scope=ToolScope(context=call_record.request.context, actor=call_record.scope.actor,
                                basis=call_record.scope.basis, policy=self._resources.tool_policy,
                                allowed_tools=call_record.request.allowed_tools),
                permissions=self._sources, limits=self._resources.tool_limits,
                session=self._trace, inference_results=self,
            )
            try:
                execution = await executor.execute(
                    result.tool_requests[0], timeout_ms=self._resources.tool_timeout_ms,
                    requesting_call_id=call_id, request_ordinal=0,
                )
            except asyncio.CancelledError:
                if executor.cancelled_execution is not None:
                    self._tools.append(executor.cancelled_execution)
                self._blocked = True
                raise
            self._tools.append(execution)
            reference = InputRef(input_id=tool_result_id(execution.action_id),
                                 representation="tool_result")
            saved_input = executor.get_saved_input(reference)
            if saved_input is not None:
                self._inputs[reference.input_id + ":tool_result"] = saved_input
            if execution.status == TOOL_CALL_SUCCEEDED:
                # Save the records issued by the original source reader before permitting another
                # model call; failed acknowledgement cannot imply no source work.
                self._blocked = True
                await self._sources.consume(execution)
                await self._verify_sources()
                current = self._selection()
                if current[:2] != selection[:2] or current[2][:len(selection[2])] != selection[2]:
                    raise ValueError("the source read changed the starting data or earlier read records")
                await self._publish_sources()
                self._blocked = False
            elif execution.handler_invoked:
                self._blocked = True
            self._call_waiting_for_tools = None
            return (execution,)
        finally:
            self._busy = False
