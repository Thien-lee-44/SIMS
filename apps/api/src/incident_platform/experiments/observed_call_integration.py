"""Actual owned inference/tool bridge for observation-only SOP2 consumers.

This is an in-process execution component, not a config6 adapter or a native
run/archive writer. Role policy, output4 acceptance and durable terminal owners
remain separate; an imported result or source receipt cannot authorize dispatch.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from hashlib import sha256
from typing import Protocol, Self

import rfc8785
from pydantic import BaseModel, model_validator

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls, PendingCallCapture
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_profile import SourceToolProfileV2
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceLimits,
    InferenceRequest,
    InferenceResult,
    ModelIdentity,
    PositiveInt,
    RunContext,
    ToolDeclaration,
)
from incident_platform.output.common_model import BoundRawBasis, CommonBasis
from incident_platform.output.full_model import FullRecord
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolExecutor, ToolRegistry
from incident_platform.tools.model import (
    CancelledToolExecution,
    ToolExecution,
    ToolLimits,
    ToolScope,
)
from incident_platform.tracing.inference import InferenceTraceScope
from incident_platform.tracing.model import InputRef, RawEvidenceBasis, StateBasis, ToolPolicy
from incident_platform.tracing.session import TraceSession


def _bytes(value: BaseModel) -> bytes:
    return rfc8785.dumps(value.model_dump(mode="json"))


class ObservedCallResources(FullRecord):
    """Nested effective resources; not an independently serialized experiment schema."""

    model: ModelIdentity
    settings: GenerationSettings
    limits: InferenceLimits
    timeout_ms: PositiveInt
    max_calls: PositiveInt
    source_profile: SourceToolProfileV2
    tools: tuple[FrozenTool, ...]
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.timeout_ms > self.limits.max_timeout_ms:
            raise ValueError("observed call timeout exceeds installed inference bounds")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("observed tool timeout exceeds installed tool bounds")
        names = tuple(tool.declaration.name for tool in self.tools)
        if names != tuple(sorted(set(names))):
            raise ValueError("frozen observed tools must have distinct sorted names")
        return self


class ObservedSourceOwner(Protocol):
    """Installed owner interface, never a model-supplied observation importer."""

    context: RunContext

    @property
    def registry(self) -> ToolRegistry: ...

    @property
    def basis(self) -> CommonBasis: ...

    @property
    def evidence_sources(self) -> tuple[EvidenceSourceRef, ...]: ...

    @property
    def source_profile(self) -> SourceToolProfileV2: ...

    @property
    def delivered_receipt_ids(self) -> tuple[str, ...]: ...

    async def verify_basis(
        self, basis: CommonBasis, evidence_sources: tuple[EvidenceSourceRef, ...],
    ) -> object: ...

    async def verify_receipt(self, receipt_id: str) -> object: ...

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool: ...

    async def consume(self, execution: ToolExecution) -> None: ...


class OwnedObservedCalls:
    """Use original owned reservations and the registered executor without State writes.

    An uncertain tool/receipt outcome blocks this instance. It has no reset or
    imported-prefix constructor. Durable recovery belongs to the actual original
    call/source owners; creating a new wrapper is not a recovery procedure.
    """

    def __init__(
        self, *, resources: ObservedCallResources, calls: OwnedCommonCalls,
        sources: ObservedSourceOwner, trace: TraceSession,
        publish_sources: Callable[[], Awaitable[None]],
    ) -> None:
        self._resources = ObservedCallResources.model_validate(source_snapshot(resources))
        self._calls, self._sources, self._trace = calls, sources, trace
        self._publish_sources = publish_sources
        self._issued: set[str] = set()
        self._selections: dict[str, tuple[bytes, tuple[bytes, ...], tuple[str, ...]]] = {}
        self._consumed: set[str] = set()
        self._tools: list[ToolExecution | CancelledToolExecution] = []
        self._inputs: dict[str, bytes] = {}
        self._pending_tool_call: str | None = None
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
            raise ValueError("actual observed source owner differs from trace identities")
        for expected in selected.tools:
            actual = self._sources.registry.resolve(expected.declaration)
            if actual is None or FrozenTool(
                declaration=actual.declaration, input_contract=actual.input_contract,
                output_contract=actual.output_contract, effects=actual.effects,
            ) != expected:
                raise ValueError("actual observed registry differs from frozen tools")

    def _enter(self) -> None:
        if self._blocked or self._busy:
            raise ValueError("observed call/source owner is pending or unresolved")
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

    async def _verify_frozen_selection(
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
        version = None if isinstance(basis, BoundRawBasis) else basis.state.state_version
        if (context.run_id, context.trace_id, context.incident_id) != self._trace.context_ids:
            raise ValueError("observed request differs from original run identities")
        if context.state_version != version:
            raise ValueError("observed request differs from actual source State basis")
        if isinstance(basis, BoundRawBasis):
            if not isinstance(scope.basis, RawEvidenceBasis):
                raise ValueError("raw observed source cannot be presented as State")
        elif not isinstance(scope.basis, StateBasis) or scope.basis.state != basis.state:
            raise ValueError("observed trace basis differs from actual State source")
        if (request.model != selected.model or request.settings != selected.settings
                or request.timeout_ms != selected.timeout_ms):
            raise ValueError("observed request changed frozen model/settings/timeout")
        allowed = tuple(tool.declaration for tool in selected.tools)
        if any(tool not in allowed for tool in request.allowed_tools):
            raise ValueError("observed request selects a tool outside frozen resources")

    @property
    def prefix(self) -> tuple[PendingCallCapture, ...]:
        return self._calls.prefix

    @property
    def resources(self) -> ObservedCallResources:
        return ObservedCallResources.model_validate(source_snapshot(self._resources))

    @property
    def retained_inputs(self) -> dict[str, bytes]:
        return dict(self._inputs)

    @property
    def tools(self) -> tuple[ToolExecution | CancelledToolExecution, ...]:
        return tuple(replace(value, result=(type(value.result).model_validate(source_snapshot(value.result))
                    if value.result is not None else None)) for value in self._tools)

    @property
    def settled(self) -> bool:
        return (not self._blocked and not self._busy and self._pending_tool_call is None
                and self._calls.publication_settled)

    def timeout_tail_published(self, call_id: str) -> bool:
        """Acknowledge original result evidence without opening the blocked owner."""
        return (not self._blocked and not self._busy and self._pending_tool_call is None
                and self._calls.result_publication_acknowledged(call_id))

    def require_source_owner(self, sources: ObservedSourceOwner) -> None:
        if sources is not self._sources or not self.settled:
            raise ValueError("original observed source owner is unavailable or unsettled")
        self._require_installation()
        self._calls.require_settled()

    async def verify_call_selection(self, call_id: str) -> None:
        if call_id not in self._issued:
            raise ValueError("original observed request is unavailable")
        await self._verify_frozen_selection(self._selections[call_id])

    async def rebind_sources(
        self, sources: ObservedSourceOwner, *,
        verify_transition: Callable[[StateBinding, StateBinding], Awaitable[None]],
    ) -> None:
        """Advance after a genuine owned role commit without resetting call/tool budgets.

        The installed role owner verifies the original commit receipt chain and
        current canonical head. This is not a callback supplied by a role response.
        Earlier source observations retain their old basis in original archives;
        they are not silently promoted to observations of the new State.
        """
        self._enter()
        try:
            if self._pending_tool_call is not None:
                raise ValueError("cannot rebind sources with unconsumed original tool requests")
            before, after = self._sources.basis, sources.basis
            if isinstance(before, BoundRawBasis) or isinstance(after, BoundRawBasis):
                raise ValueError("raw B1 cannot acquire a State transition or rebinding")
            if (before.state.run_id, before.state.incident_id) != (after.state.run_id, after.state.incident_id):
                raise ValueError("observed source rebinding crossed run/incident ownership")
            if after.state.state_version <= before.state.state_version:
                raise ValueError("observed source rebinding requires a strictly advanced original State")
            if (sources.context.run_id, sources.context.trace_id, sources.context.incident_id) != self._trace.context_ids:
                raise ValueError("observed source rebinding changed original trace ownership")
            if (sources.evidence_sources != self._sources.evidence_sources
                    or sources.source_profile != self._resources.source_profile
                    or sources.delivered_receipt_ids):
                raise ValueError("observed rebinding changed evidence/resources or rebased old source receipts")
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
        return next((capture.result for capture in self._calls.prefix
                     if capture.request.call_id == call_id), None)

    async def invoke(
        self, request: InferenceRequest, *, scope: InferenceTraceScope,
    ) -> InferenceResult:
        self._enter()
        try:
            if self._pending_tool_call is not None:
                raise ValueError("original tool requests have not been consumed")
            request = InferenceRequest.model_validate(source_snapshot(request))
            scope = InferenceTraceScope.model_validate(source_snapshot(scope))
            self._check_request(request, scope)
            if request.call_id in self._issued:
                raise ValueError("original observed call cannot repeat")
            self._issued.add(request.call_id)
            selection = self._selection()
            self._selections[request.call_id] = selection
            self._inputs[request.call_id + ":inference_request"] = _bytes(request)

            async def current() -> None:
                await self._verify_frozen_selection(selection)

            result = await self._calls.invoke(request, scope=scope, verify_current=current)
            if result.tool_requests:
                self._pending_tool_call = request.call_id
            return result
        finally:
            self._busy = False

    async def decline_pending_tools(self, *, call_id: str) -> None:
        """Settle a rejected request before dispatch without recording a tool execution."""
        self._enter()
        try:
            if call_id != self._pending_tool_call or call_id in self._consumed:
                raise ValueError("no unconsumed original observed tool request for this call")
            capture = next(item for item in self._calls.prefix if item.request.call_id == call_id)
            if capture.result is None or capture.result.status != "completed" or not capture.result.tool_requests:
                raise ValueError("tool refusal requires original completed inference with tool requests")
            self._check_request(capture.request, capture.scope)
            await self._verify_frozen_selection(self._selections[call_id])
            self._consumed.add(call_id)
            self._pending_tool_call = None
        finally:
            self._busy = False

    async def consume_tools(self, *, call_id: str) -> tuple[ToolExecution, ...]:
        self._enter()
        try:
            if call_id != self._pending_tool_call or call_id in self._consumed:
                raise ValueError("no unconsumed original observed tool request for this call")
            capture = next(item for item in self._calls.prefix if item.request.call_id == call_id)
            result = capture.result
            if result is None or result.status != "completed":
                raise ValueError("source dispatch requires original completed inference")
            if (len(result.tool_requests) != 1
                    or len(self._tools) >= self._resources.tool_limits.max_attempts):
                raise ValueError("observed source operation exceeds frozen per-call/attempt bounds")
            self._check_request(capture.request, capture.scope)
            selection = self._selections[call_id]
            await self._verify_frozen_selection(selection)
            self._consumed.add(call_id)
            executor = ToolExecutor(
                self._sources.registry,
                scope=ToolScope(context=capture.request.context, actor=capture.scope.actor,
                                basis=capture.scope.basis, policy=self._resources.tool_policy,
                                allowed_tools=capture.request.allowed_tools),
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
            reference = InputRef(input_id="tool-result-" + sha256(execution.action_id.encode()).hexdigest(),
                                 representation="tool_result")
            retained = executor.retained_input(reference)
            if retained is not None:
                self._inputs[reference.input_id + ":tool_result"] = retained
            if execution.status == "succeeded":
                # Persist original source owner receipts before permitting another
                # model call; failed acknowledgement cannot imply no source work.
                self._blocked = True
                await self._sources.consume(execution)
                await self._verify_sources()
                current = self._selection()
                if current[:2] != selection[:2] or current[2][:len(selection[2])] != selection[2]:
                    raise ValueError("read-only observation changed original basis or prior receipts")
                await self._publish_sources()
                self._blocked = False
            elif execution.handler_invoked:
                self._blocked = True
            self._pending_tool_call = None
            return (execution,)
        finally:
            self._busy = False
