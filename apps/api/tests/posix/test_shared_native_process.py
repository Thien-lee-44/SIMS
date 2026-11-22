"""Inherited POSIX supervision with a disposable Python stub, not model execution."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from incident_platform.inference import InferenceLimits, InferencePort, _local_tool_worker
from incident_platform.inference.local_tool_transformers import MODEL, PROFILE_VERSION
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceRequest,
    Message,
    PromptReference,
    RunContext,
)
from incident_platform.inference.shared_native_adapter import SharedNativeAdapter
from incident_platform.inference.shared_native_codec import InstalledProjection
from incident_platform.tools.executor import ToolRegistry


def installation(tmp_path, monkeypatch, *, wait=False):
    worker = tmp_path / "worker.py"
    reply = {"completion": "```json\n{}\n```", "input_tokens": 9, "output_tokens": 7,
        "generation_ms": 2, "finish_reason": "eos", "profile_version": PROFILE_VERSION}
    worker.write_text("import json,sys,time\njson.load(sys.stdin)\n" +
                     ("time.sleep(30)\n" if wait else "") + "print(" + repr(json.dumps(reply)) + ")\n")
    monkeypatch.setattr(_local_tool_worker, "__file__", str(worker))
    schema = {"type": "object"}
    prompt = PromptReference(prompt_id="test-native-single", prompt_version="r1")
    projection = InstalledProjection(schema_id="native_call_projection", schema_version="1.0.0",
        projection_id="single", mode="single_agent", role=None, prompt=prompt,
        system_message="Read actual supplied inputs.", allowed_tools=(), response_schema_json=json.dumps(schema))
    adapter = SharedNativeAdapter(python=Path(sys.executable), snapshot=tmp_path, registry=ToolRegistry(()),
        catalog=(), projections=(projection,), projection_id="single")
    request = InferenceRequest(call_id="native-call", context=RunContext(run_id="run", incident_id="incident",
        trace_id="trace", state_version=None, role=None), model=MODEL,
        settings=GenerationSettings(settings_version=adapter.settings_version, temperature=0.0,
            top_p=None, seed=None, max_output_tokens=32), prompt=prompt,
        messages=(Message(role="system", content=projection.system_message), Message(role="user", content=json.dumps({
            "reasoning_input": {}, "within_run_tool_transcript": [], "semantic_response_contract": schema,
            "available_sop_steps": [], "available_raw_findings": []}))), allowed_tools=(), timeout_ms=1000)
    limits = InferenceLimits(max_input_chars=100000, max_tools=1, max_output_chars=131072,
        max_tool_requests=1, max_timeout_ms=120000)
    return adapter, request, InferencePort(adapter, limits=limits), reply


async def test_inherited_process_keeps_unrepaired_raw_completion_and_actual_usage(tmp_path, monkeypatch):
    adapter, request, port, reply = installation(tmp_path, monkeypatch)
    result = await port.invoke(request)
    assert result.status == "completed" and result.completion_text == reply["completion"]
    assert result.adapter_invoked and result.usage.input_tokens.value == 9
    assert not result.tool_requests and not adapter._active


async def test_inherited_timeout_cleans_actual_stub_process(tmp_path, monkeypatch):
    adapter, request, port, _ = installation(tmp_path, monkeypatch, wait=True)
    result = await port.invoke(request.model_copy(update={"timeout_ms": 50}))
    assert result.status == "timeout" and result.adapter_invoked
    async with asyncio.timeout(2):
        while adapter._active:
            await asyncio.sleep(0.01)
    assert not adapter._active


async def test_postawait_installation_drift_discards_content_without_hiding_invocation(tmp_path, monkeypatch):
    from incident_platform.inference.local_tool_transformers import LocalToolTransformersAdapter
    from incident_platform.inference.model import (
        AdapterResponse,
        EffectiveSetting,
        Measurement,
        Usage,
    )

    _adapter, request, port, _ = installation(tmp_path, monkeypatch)
    async def changed(self, selected):
        await asyncio.sleep(0)
        self._projection_id = "not-installed"
        return AdapterResponse(resolved_model=MODEL, completion_text="{}", tool_requests=(), finish_reason="eos",
            effective_settings=tuple(EffectiveSetting(name=n, requested=selected.settings.requested(n),
                effective=selected.settings.requested(n), status="not_requested" if selected.settings.requested(n) is None else "applied", reason=None)
                for n in ("temperature", "top_p", "max_output_tokens", "seed")),
            usage=Usage(input_tokens=Measurement.reported(1), output_tokens=Measurement.reported(1), provider_latency_ms=Measurement.reported(1)))
    monkeypatch.setattr(LocalToolTransformersAdapter, "generate", changed)
    result = await port.invoke(request)
    assert result.status != "completed" and result.adapter_invoked and result.completion_text is None


@pytest.mark.parametrize("fault", ["codec", "path", "identity"])
def test_installed_capability_drift_rejects_before_worker(tmp_path, monkeypatch, fault):
    from incident_platform.inference import InferenceRequestError

    adapter, request, _port, _ = installation(tmp_path, monkeypatch)
    if fault == "codec":
        adapter._codec = object()
    elif fault == "path":
        adapter._python = Path("foreign-interpreter")
    else:
        adapter._shared_identity["codec"] = "foreign"
    with pytest.raises(InferenceRequestError):
        adapter.input_size(request)
    assert not adapter._active


def test_unknown_installed_projection_rejects_construction(tmp_path, monkeypatch):
    adapter, _request, _port, _ = installation(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="one installed projection"):
        SharedNativeAdapter(python=Path(sys.executable), snapshot=tmp_path, registry=ToolRegistry(()),
            catalog=(), projections=adapter._projections, projection_id="foreign")


@pytest.mark.parametrize("cleanup_status", ["completed", "failed", "cancelled"])
@pytest.mark.parametrize("cancel_during_read", [False, True])
async def test_dispatcher_owns_actual_cleanup_through_repeated_cancellation(
    tmp_path, monkeypatch, cancel_during_read, cleanup_status
):
    from incident_platform.inference import ProviderError, local_tool_transformers
    from incident_platform.inference.shared_native_adapter import SharedNativeDispatcher

    adapter, request, _, reply = installation(tmp_path, monkeypatch)
    original = adapter._projections[0]
    alternate = original.model_copy(update={"projection_id": "alternate", "prompt":
        original.prompt.model_copy(update={"prompt_id": "alternate"})})
    dispatcher = SharedNativeDispatcher(python=Path(sys.executable), snapshot=tmp_path,
        registry=ToolRegistry(()), catalog=(), projections=(original, alternate))
    request = request.model_copy(update={"settings": request.settings.model_copy(
        update={"settings_version": dispatcher.settings_version})})
    second = request.model_copy(update={"prompt": alternate.prompt})
    read_entered, cleanup_entered, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    launched, cleaned = [], []

    class Input:
        def write(self, value):
            assert value
        async def drain(self):
            pass
        def close(self):
            pass

    class Output:
        used = False
        async def read(self, maximum):
            read_entered.set()
            if cancel_during_read and not release.is_set():
                await asyncio.Event().wait()
            if self.used:
                return b""
            self.used = True
            return json.dumps(reply).encode()

    class Process:
        def __init__(self):
            self.stdin, self.stdout = Input(), Output()
        async def wait(self):
            return 0

    async def launch(*args, **kwargs):
        process = Process()
        launched.append(process)
        return process

    async def stop(process):
        cleanup_entered.set()
        await release.wait()
        if cleanup_status == "failed":
            raise RuntimeError("scripted cleanup failure")
        if cleanup_status == "cancelled":
            raise asyncio.CancelledError
        cleaned.append(process)

    monkeypatch.setattr(local_tool_transformers.asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(local_tool_transformers, "_stop", stop)
    task = asyncio.create_task(dispatcher.generate(request))
    if cancel_during_read:
        await read_entered.wait()
        task.cancel()
    await cleanup_entered.wait()
    # Cancellation at the shield await detaches actual cleanup from the coroutine.
    task.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ProviderError) as busy:
        await dispatcher.generate(second)
    assert busy.value.provider_code == "local-worker-busy"
    assert len(launched) == 1 and not cleaned
    assert dispatcher._active
    release.set()
    if cleanup_status != "completed":
        cleanup = dispatcher._adapters[0]._dispatch_cleanup
        assert cleanup is not None
        await asyncio.gather(cleanup, return_exceptions=True)
        assert dispatcher._active and not cleaned and len(launched) == 1
        with pytest.raises(ProviderError):
            await dispatcher.generate(second)
        return
    async with asyncio.timeout(2):
        while dispatcher._active:
            await asyncio.sleep(0)
    assert cleaned == launched
    result = await dispatcher.generate(second)
    assert result.completion_text == reply["completion"]
    assert len(launched) == len(cleaned) == 2


async def test_dispatcher_capability_releases_only_known_completed_lifetimes(tmp_path, monkeypatch):
    from incident_platform.inference.shared_native_adapter import _DispatchNativeCapability

    adapter, _, _, _ = installation(tmp_path, monkeypatch)
    capability = _DispatchNativeCapability(python=Path(sys.executable), snapshot=tmp_path,
        registry=ToolRegistry(()), catalog=(), projections=adapter._projections, projection_id="single")
    released = []
    capability.release_after_cleanup(lambda: released.append("no child acquired"))
    assert released == ["no child acquired"]
    async def completed():
        return None
    cleanup = asyncio.create_task(completed())
    capability._retain_cleanup(cleanup)
    await cleanup
    capability.release_after_cleanup(lambda: released.append("actual cleanup completed"))
    assert released == ["no child acquired", "actual cleanup completed"]
