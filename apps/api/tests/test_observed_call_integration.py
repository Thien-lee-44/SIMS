"""Actual fake-provider/tool dispatch; source service semantics have separate tests.

The source stub deliberately tests ownership/ordering only, not DEV30 ingestion
or SOP findings. No fixture here is campaign evidence or a native archive.
"""

import pytest
from pydantic import BaseModel
from test_action_trace_runtime import new_session, scope
from test_inference_port import LIMITS, fixed_clock, fixed_monotonic, make_request
from trace_fixtures import state_binding

from incident_platform.experiments.observed_call_integration import (
    ObservedCallResources,
    OwnedObservedCalls,
)
from incident_platform.experiments.owned_common_calls import OwnedCommonCalls
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_profile import SourceToolProfileV2
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import ToolDeclaration, ToolRequest
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.state.binding import StateBinding
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolDefinition, ToolLimits
from incident_platform.tracing.model import StateBasis, ToolContract, ToolPolicy


class Payload(BaseModel):
    resource_id: str


class Sources:
    def __init__(self, context):
        self.context = context
        self.basis = StateOutputBasis(kind="state", state=StateBinding.model_validate(state_binding()))
        self.evidence_sources = ()
        self.source_profile = SourceToolProfileV2(sop=(), digital_twin=())
        self.delivered_receipt_ids = ()
        self.checked = 0
        self.invoked = 0
        self.registry = ToolRegistry((self.definition(),))

    def definition(self):
        async def read(_context, arguments):
            self.invoked += 1
            return arguments

        return ToolDefinition(
            ToolDeclaration(name="synthetic.observed.read", version="2.0.0"),
            ToolContract(schema_id="synthetic_arguments", schema_version="1.0.0"),
            ToolContract(schema_id="synthetic_observation", schema_version="2.0.0"),
            Payload, Payload, read,
        )

    async def verify_basis(self, basis, evidence):
        self.checked += 1
        assert basis == self.basis and evidence == self.evidence_sources
        return ()

    async def verify_receipt(self, receipt_id):
        assert receipt_id in self.delivered_receipt_ids
        return receipt_id

    def authorize(self, context, tool, arguments):
        return context == self.context

    async def consume(self, execution):
        assert execution.handler_invoked and execution.status == "succeeded"
        self.delivered_receipt_ids = (*self.delivered_receipt_ids, execution.action_id)


def installed(replies, *, fail_publication=False, mutate_on_reservation=False):
    adapter = FakeInferenceAdapter(replies)
    trace = new_session()
    declaration = ToolDeclaration(name="synthetic.observed.read", version="2.0.0")
    request = make_request(tools=(declaration,))
    request = request.model_copy(update={"context": request.context.model_copy(update={"state_version": 0})})
    sources = Sources(request.context)
    definition = sources.definition()
    resources = ObservedCallResources(
        model=request.model, settings=request.settings, limits=LIMITS,
        timeout_ms=request.timeout_ms, max_calls=3, source_profile=sources.source_profile,
        tools=(FrozenTool(declaration=definition.declaration, input_contract=definition.input_contract,
                          output_contract=definition.output_contract, effects=definition.effects),),
        tool_limits=ToolLimits(max_input_chars=1000, max_output_bytes=10000,
                               max_timeout_ms=1000, max_attempts=2),
        tool_policy=ToolPolicy(allowlist_id="synthetic", allowlist_version="r1",
                               permission_policy_id="synthetic", permission_policy_version="r1"),
        tool_timeout_ms=1000,
    )
    retained = []

    async def publish(prefix):
        retained.append(prefix)
        if mutate_on_reservation and prefix[-1].result is None:
            sources.delivered_receipt_ids = ("unrelated-new-source",)

    published = []

    async def publish_sources():
        published.append(sources.delivered_receipt_ids)
        if fail_publication:
            raise RuntimeError("lost source receipt acknowledgement")

    times, ticks = fixed_clock(), fixed_monotonic()
    calls = OwnedCommonCalls(adapter=adapter, limits=LIMITS, max_calls=3, trace=trace,
                             publish=publish, clock=lambda: next(times), monotonic=lambda: next(ticks))
    bridge = OwnedObservedCalls(resources=resources, calls=calls, sources=sources,
                                trace=trace, publish_sources=publish_sources)
    trace_scope = scope(basis=StateBasis(kind="incident_state", state=sources.basis.state))
    return bridge, sources, adapter, request, trace_scope, retained, published


def tool_reply():
    return FakeReply(tool_requests=(ToolRequest(name="synthetic.observed.read", version="2.0.0",
                                                arguments_json='{"resource_id":"source-1"}'),))


async def test_actual_tools_use_owned_result_and_publish_receipts_before_next_call():
    bridge, sources, adapter, request, trace_scope, retained, published = installed(
        [tool_reply(), FakeReply(completion_text="next")],
    )
    result = await bridge.invoke(request, scope=trace_scope)
    assert retained[0][0].result is None and retained[-1][0].result == result
    assert not bridge.settled and not published
    with pytest.raises(ValueError, match="not been consumed"):
        await bridge.invoke(request.model_copy(update={"call_id": "too-early"}), scope=trace_scope)
    executed = await bridge.consume_tools(call_id=request.call_id)
    assert executed[0].status == "succeeded" and sources.invoked == 1
    assert published == [sources.delivered_receipt_ids] and bridge.settled
    assert any(key.endswith(":tool_result") for key in bridge.retained_inputs)
    with pytest.raises(ValueError, match="unconsumed"):
        await bridge.consume_tools(call_id=request.call_id)
    await bridge.invoke(request.model_copy(update={"call_id": "next"}), scope=trace_scope)
    assert len(adapter.received) == 2


async def test_receipt_publication_uncertainty_blocks_more_dispatch():
    bridge, _sources, adapter, request, trace_scope, *_ = installed([tool_reply()], fail_publication=True)
    await bridge.invoke(request, scope=trace_scope)
    with pytest.raises(RuntimeError, match="acknowledgement"):
        await bridge.consume_tools(call_id=request.call_id)
    assert not bridge.settled
    with pytest.raises(ValueError, match="unresolved"):
        await bridge.invoke(request.model_copy(update={"call_id": "next"}), scope=trace_scope)
    assert len(adapter.received) == 1


async def test_source_drift_after_reservation_does_not_dispatch():
    bridge, _sources, adapter, request, trace_scope, retained, _ = installed(
        [], mutate_on_reservation=True,
    )
    with pytest.raises(ValueError, match="no longer current"):
        await bridge.invoke(request, scope=trace_scope)
    assert adapter.received == []
    assert len(retained) == 1 and retained[0][0].result is None
    assert not bridge.settled


async def test_changed_settings_reject_before_reserving():
    bridge, _sources, adapter, request, trace_scope, retained, _ = installed([])
    changed = request.model_copy(update={"settings": request.settings.model_copy(update={"temperature": 0.5})})
    with pytest.raises(ValueError, match="frozen model/settings"):
        await bridge.invoke(changed, scope=trace_scope)
    assert adapter.received == [] and retained == []


async def test_unowned_call_id_cannot_dispatch_tool():
    bridge, sources, adapter, _request, _scope, *_ = installed([])
    with pytest.raises(ValueError, match="unconsumed"):
        await bridge.consume_tools(call_id="imported-call")
    assert sources.invoked == 0 and adapter.received == []


async def test_owned_state_rebinding_preserves_original_tool_and_call_budgets():
    bridge, sources, adapter, request, trace_scope, *_ = installed([tool_reply(), tool_reply(), tool_reply()])
    await bridge.invoke(request, scope=trace_scope)
    await bridge.consume_tools(call_id=request.call_id)
    following = Sources(request.context.model_copy(update={"state_version": 1}))
    following.basis = StateOutputBasis(kind="state", state=StateBinding.model_validate(state_binding(1)))
    verified = []

    async def owned_transition(before, after):
        verified.append((before, after))

    await bridge.rebind_sources(following, verify_transition=owned_transition)
    assert verified == [(sources.basis.state, following.basis.state)]
    assert len(bridge.prefix) == 1 and len(bridge.tools) == 1
    next_request = request.model_copy(update={"call_id": "next", "context": following.context})
    next_scope = trace_scope.model_copy(update={"basis": StateBasis(kind="incident_state", state=following.basis.state)})
    await bridge.invoke(next_request, scope=next_scope)
    await bridge.consume_tools(call_id="next")
    await bridge.invoke(next_request.model_copy(update={"call_id": "third"}), scope=next_scope)
    with pytest.raises(ValueError, match="bounds"):
        await bridge.consume_tools(call_id="third")
    assert len(bridge.tools) == 2 and len(adapter.received) == 3


async def test_declining_repeated_tool_request_preserves_original_calls_without_dispatch() -> None:
    bridge, sources, adapter, request, trace_scope, retained, published = installed(
        [tool_reply(), tool_reply()],
    )
    await bridge.invoke(request, scope=trace_scope)
    await bridge.consume_tools(call_id=request.call_id)
    repeated = request.model_copy(update={"call_id": "repeated"})
    result = await bridge.invoke(repeated, scope=trace_scope)
    assert not bridge.settled
    with pytest.raises(ValueError, match="unconsumed"):
        await bridge.decline_pending_tools(call_id=request.call_id)
    await bridge.decline_pending_tools(call_id=repeated.call_id)
    assert bridge.settled
    assert retained[-1][-1].result == result and result.tool_requests
    assert len(bridge.prefix) == len(adapter.received) == 2
    assert len(bridge.tools) == len(published) == sources.invoked == 1
    with pytest.raises(ValueError, match="unconsumed"):
        await bridge.consume_tools(call_id=repeated.call_id)
