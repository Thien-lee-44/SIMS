"""Check shared worker process cleanup with a small Python program."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from incident_platform.inference import InferenceLimits, InferencePort, _transformers_tool_worker
from incident_platform.inference._transformers_tool_worker import WORKER_KIND
from incident_platform.inference.comparison_worker import ComparisonWorkerAdapter
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_TIMED_OUT,
    GenerationSettings,
    InferenceRequest,
    Message,
    PromptReference,
    RunContext,
)
from incident_platform.inference.transformers_tool_adapter import MODEL
from incident_platform.tools.executor import ToolRegistry


def installation(tmp_path, monkeypatch, *, wait=False):
    worker = tmp_path / "worker.py"
    reply = {"completion": "```json\n{}\n```", "input_tokens": 9, "output_tokens": 7,
        "generation_ms": 2, "finish_reason": "eos", "worker_kind": WORKER_KIND}
    worker.write_text("import json,sys,time\njson.load(sys.stdin)\n" +
                     ("time.sleep(30)\n" if wait else "") + "print(" + repr(json.dumps(reply)) + ")\n")
    monkeypatch.setattr(_transformers_tool_worker, "__file__", str(worker))
    prompt = PromptReference(prompt_id="read_request", instruction_set="use_given_details")
    adapter = ComparisonWorkerAdapter(
        python=Path(sys.executable), model_files=tmp_path, registry=ToolRegistry(()),
        declarations=(),
    )
    request = InferenceRequest(
        call_id="worker_call",
        context=RunContext(run_id="sample_run", incident_id="reported_incident",
                           trace_id="sample_trace", state_version=None, role=None),
        model=MODEL, settings=GenerationSettings(
            settings_id=adapter.settings_id, temperature=0.0, top_p=None, seed=None, max_output_tokens=32,
        ), prompt=prompt, messages=(
            Message(role="system", content="Read the supplied facts."),
            Message(role="user", content='{"raw_evidence": [], "source_observations": []}'),
        ), allowed_tools=(), timeout_ms=1000,
    )
    limits = InferenceLimits(max_input_chars=100000, max_tools=1, max_output_chars=131072,
        max_tool_requests=1, max_timeout_ms=120000)
    return adapter, request, InferencePort(adapter, limits=limits), reply


async def test_inherited_process_keeps_unrepaired_raw_completion_and_actual_usage(tmp_path, monkeypatch):
    adapter, request, port, reply = installation(tmp_path, monkeypatch)
    result = await port.invoke(request)
    assert result.status == CALL_COMPLETED and result.completion_text == reply["completion"]
    assert result.adapter_invoked and result.usage.input_tokens.value == 9
    assert not result.tool_requests and not adapter._active


async def test_inherited_timeout_cleans_actual_stub_process(tmp_path, monkeypatch):
    adapter, request, port, _ = installation(tmp_path, monkeypatch, wait=True)
    result = await port.invoke(request.model_copy(update={"timeout_ms": 50}))
    assert result.status == CALL_TIMED_OUT and result.adapter_invoked
    async with asyncio.timeout(2):
        while adapter._active:
            await asyncio.sleep(0.01)
    assert not adapter._active


async def test_postawait_installation_drift_discards_content_without_hiding_invocation(tmp_path, monkeypatch):
    from incident_platform.inference.model import (
        AdapterResponse,
        EffectiveSetting,
        Measurement,
        Usage,
    )
    from incident_platform.inference.transformers_tool_adapter import TransformersToolAdapter

    _adapter, request, port, _ = installation(tmp_path, monkeypatch)
    async def changed(self, selected):
        await asyncio.sleep(0)
        self._model_files = tmp_path / "different_model"
        return AdapterResponse(resolved_model=MODEL, completion_text="{}", tool_requests=(), finish_reason="eos",
            effective_settings=tuple(EffectiveSetting(name=n, requested=selected.settings.requested(n),
                effective=selected.settings.requested(n), status="not_requested" if selected.settings.requested(n) is None else "applied", reason=None)
                for n in ("temperature", "top_p", "max_output_tokens", "seed")),
            usage=Usage(input_tokens=Measurement.reported(1), output_tokens=Measurement.reported(1), provider_latency_ms=Measurement.reported(1)))
    monkeypatch.setattr(TransformersToolAdapter, "generate", changed)
    result = await port.invoke(request)
    assert result.status != CALL_COMPLETED and result.adapter_invoked and result.completion_text is None


@pytest.mark.parametrize("fault", ["codec", "path", "identity"])
def test_installed_capability_drift_rejects_before_worker(tmp_path, monkeypatch, fault):
    from incident_platform.inference import InferenceRequestError

    adapter, request, _port, _ = installation(tmp_path, monkeypatch)
    if fault == "codec":
        adapter._codec = object()
    elif fault == "path":
        adapter._python = Path("foreign-interpreter")
    else:
        adapter._identity["comparison_messages"] = "changed_code"
    with pytest.raises(InferenceRequestError):
        adapter.input_size(request)
    assert not adapter._active


@pytest.mark.parametrize("cleanup_status", ["completed", "failed", "cancelled"])
@pytest.mark.parametrize("cancel_during_read", [False, True])
async def test_worker_waits_for_cleanup_after_repeated_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_during_read: bool, cleanup_status: str
) -> None:
    from incident_platform.inference import ProviderError, transformers_tool_adapter
    adapter, request, _, reply = installation(tmp_path, monkeypatch)
    second = request.model_copy(update={"call_id": "next_model_call"})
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

    monkeypatch.setattr(transformers_tool_adapter.asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(transformers_tool_adapter, "_stop", stop)
    task = asyncio.create_task(adapter.generate(request))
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
        await adapter.generate(second)
    assert busy.value.provider_code == "transformers-worker-busy"
    assert len(launched) == 1 and not cleaned
    assert adapter._active
    release.set()
    if cleanup_status != "completed":
        cleanup = adapter._child_cleanup
        assert cleanup is not None
        await asyncio.gather(cleanup, return_exceptions=True)
        assert not cleaned and len(launched) == 1
        with pytest.raises(ProviderError):
            await adapter.generate(second)
        return
    async with asyncio.timeout(2):
        while adapter._active:
            await asyncio.sleep(0)
    assert cleaned == launched
    result = await adapter.generate(second)
    assert result.completion_text == reply["completion"]
    assert len(launched) == len(cleaned) == 2
