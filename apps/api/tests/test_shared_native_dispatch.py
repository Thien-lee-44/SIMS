"""Sealed dispatch with portable scripted transports, never model/process execution."""

import asyncio
from pathlib import Path

import pytest
from test_local_tool_codec import DECLARATIONS, registry
from test_shared_native_codec import neutral, single

from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference import shared_native_adapter as module
from incident_platform.inference.local_tool_transformers import MODEL
from incident_platform.inference.model import GenerationSettings
from incident_platform.inference.port import InferenceRequestError, ProviderError


@pytest.fixture
def installation(monkeypatch):
    transports = []

    class Scripted:
        def __init__(self, *, registry, catalog, projections, projection_id, **unused):
            self.registry, self.catalog, self.projections = registry, catalog, projections
            self.projection_id = projection_id
            self.identity = module.shared_rendering_identity(registry, catalog, projections)
            self.settings_version = module.shared_settings_version(self.identity)
            self.received = []
            self.hook = None
            self.started = asyncio.Event()
            self.cleaned = False
            transports.append(self)

        def release_after_cleanup(self, release):
            assert self.cleaned or not self.received
            release()

        def input_size(self, request):
            return module.shared_native_input_size(request, registry=self.registry,
                catalog=self.catalog, projections=self.projections, projection_id=self.projection_id,
                identity=self.identity)

        async def generate(self, request):
            self.input_size(request)
            self.received.append(request)
            self.started.set()
            try:
                if self.hook:
                    await self.hook()
                return await FakeInferenceAdapter([FakeReply(completion_text='  untouched Ω\n')],
                    provider=MODEL.provider).generate(request)
            finally:
                self.cleaned = True

    monkeypatch.setattr(module, "_DispatchNativeCapability", Scripted)
    originals = (single(), neutral())
    projections = tuple(pair[1] for pair in originals)
    dispatcher = module.SharedNativeDispatcher(python=Path("unused"), snapshot=Path("unused"),
        registry=registry(), catalog=DECLARATIONS, projections=projections)
    requests = tuple(pair[0].model_copy(update={"model": MODEL, "settings": GenerationSettings(
        settings_version=dispatcher.settings_version, temperature=0.0, top_p=None,
        seed=None, max_output_tokens=1536)}) for pair in originals)
    return dispatcher, requests, transports, projections


async def test_exact_routes_preserve_bytes_and_one_call_each(installation):
    dispatcher, requests, transports, _ = installation
    before = tuple(r.model_dump_json() for r in requests)
    for request in (*requests, requests[0]):
        assert dispatcher.input_size(request) >= request.input_size()
        result = await dispatcher.generate(request)
        assert result.completion_text == '  untouched Ω\n'
    assert [len(t.received) for t in transports] == [2, 1]
    assert tuple(r.model_dump_json() for r in requests) == before
    assert all(t.settings_version == dispatcher.settings_version for t in transports)


@pytest.mark.parametrize("field", ["role", "prompt", "settings", "tools", "system", "shape"])
async def test_invalid_selection_or_full_request_never_dispatches(installation, field):
    dispatcher, requests, transports, _ = installation
    request = requests[0].model_copy(deep=True)
    if field == "role":
        request = request.model_copy(update={"context": request.context.model_copy(update={"role": "unknown-role"})})
    elif field == "prompt":
        request = request.model_copy(update={"prompt": request.prompt.model_copy(update={"prompt_version": "other"})})
    elif field == "settings":
        request = request.model_copy(update={"settings": request.settings.model_copy(update={"settings_version": "other"})})
    elif field == "tools":
        request = request.model_copy(update={"allowed_tools": ()})
    elif field == "system":
        request = request.model_copy(update={"messages": (request.messages[0].model_copy(update={"content": "changed"}), request.messages[1])})
    else:
        request = request.model_copy(update={"messages": (request.messages[0], request.messages[1].model_copy(update={"content": "{}"}))})
    with pytest.raises((InferenceRequestError, ValueError)):
        await dispatcher.generate(request)
    assert not any(t.received for t in transports)


def test_ambiguous_or_empty_installation_rejected_before_transport(installation):
    _, _, transports, projections = installation
    before = len(transports)
    duplicate = projections[0].model_copy(update={"projection_id": "other-id"})
    for selected in ((), (projections[0], duplicate)):
        with pytest.raises(ValueError):
            module.SharedNativeDispatcher(python=Path("unused"), snapshot=Path("unused"),
                registry=registry(), catalog=DECLARATIONS, projections=selected)
    assert len(transports) == before


@pytest.mark.parametrize("name", ["_adapters", "_keys", "_settings_version", "_active", "provider"])
def test_installation_assignment_and_deletion_are_sealed(installation, name):
    dispatcher, _, _, _ = installation
    with pytest.raises(AttributeError):
        setattr(dispatcher, name, None)
    with pytest.raises(AttributeError):
        delattr(dispatcher, name)


async def test_caller_mutation_is_detached_and_cancel_cleans_before_reuse(installation):
    dispatcher, requests, transports, projections = installation
    # Explicit hostile mutation probe bypasses the public frozen-model setter.
    object.__setattr__(projections[0].prompt, "prompt_version", "caller-mutated")
    blocker = asyncio.Event()
    transports[0].hook = blocker.wait
    task = asyncio.create_task(dispatcher.generate(requests[0]))
    await transports[0].started.wait()
    object.__setattr__(requests[0].prompt, "prompt_version", "later-caller-mutation")
    with pytest.raises(ProviderError):
        await dispatcher.generate(requests[1])
    assert not transports[1].received
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transports[0].cleaned
    assert transports[0].received[0].prompt.prompt_version != "later-caller-mutation"
    await dispatcher.generate(requests[1])
    assert len(transports[1].received) == 1


async def test_post_await_identity_drift_discards_content_without_retry(installation):
    dispatcher, requests, transports, _ = installation
    async def drift():
        transports[0].settings_version = "substituted"
    transports[0].hook = drift
    with pytest.raises(InferenceRequestError):
        await dispatcher.generate(requests[0])
    assert len(transports[0].received) == 1 and transports[0].cleaned


async def test_transport_error_preserved_and_no_automatic_retry(installation):
    dispatcher, requests, transports, _ = installation
    original = RuntimeError("scripted failure")
    async def fail():
        raise original
    transports[0].hook = fail
    with pytest.raises(RuntimeError) as caught:
        await dispatcher.generate(requests[0])
    assert caught.value is original and len(transports[0].received) == 1
    await dispatcher.generate(requests[1])


async def test_actual_owned_role_requests_route_through_preinstalled_capabilities(monkeypatch, installation):
    import json

    from test_owned_five_roles import installed

    from incident_platform.agents.common_response import CommonRoleResponse
    from incident_platform.inference.shared_native_codec import InstalledProjection

    # Genuine owned producer with its existing transaction double; no PostgreSQL/model.
    producer, _, _, original = await installed(monkeypatch)
    await producer.run("execution")
    requests = tuple(r for r in original.received if r.context.role != "verification")
    projections = tuple(InstalledProjection(schema_id="native_call_projection", schema_version="1.0.0",
        projection_id=r.context.role, mode="role", role=r.context.role, prompt=r.prompt,
        system_message=r.messages[0].content, allowed_tools=r.allowed_tools,
        response_schema_json=json.dumps(CommonRoleResponse.model_json_schema()))
        for r in {r.context.role: r for r in requests}.values())
    transports = installation[2]
    start = len(transports)
    dispatcher = module.SharedNativeDispatcher(python=Path("unused"), snapshot=Path("unused"),
        registry=registry(), catalog=DECLARATIONS, projections=projections)
    for request in requests:
        request = request.model_copy(update={"model": MODEL, "settings": GenerationSettings(
            settings_version=dispatcher.settings_version, temperature=0.0, top_p=None,
            seed=None, max_output_tokens=1536)})
        await dispatcher.generate(request)
    assert {t.projection_id for t in transports[start:]} == {
        "situation_assessment", "evidence_checking", "sop_context_retrieval", "planning"}
    assert sum(len(t.received) for t in transports[start:]) == len(requests)


def test_differing_transport_identity_rejected_during_installation(installation, monkeypatch):
    _, _, _, projections = installation
    original = module._DispatchNativeCapability
    def changed(**kwargs):
        adapter = original(**kwargs)
        adapter.settings_version = "wrong"
        return adapter
    monkeypatch.setattr(module, "_DispatchNativeCapability", changed)
    with pytest.raises(ValueError, match="shared identity"):
        module.SharedNativeDispatcher(python=Path("unused"), snapshot=Path("unused"),
            registry=registry(), catalog=DECLARATIONS, projections=projections)
