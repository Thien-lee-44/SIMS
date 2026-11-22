"""POSIX-kernel local adapter integration; disposable Python children, no model/network."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from incident_platform.experiments.local_common_profile import LIMITS, profile_settings_version
from incident_platform.experiments.source_tool_model import source_tool_definition
from incident_platform.inference import _local_tool_worker
from incident_platform.inference.local_tool_transformers import (
    MODEL,
    PROFILE_VERSION,
    LocalToolTransformersAdapter,
)
from incident_platform.inference.model import (
    GenerationSettings,
    InferenceRequest,
    Message,
    PromptReference,
    RunContext,
    ToolDeclaration,
)
from incident_platform.inference.port import (
    InferencePort,
    InferenceRequestError,
    InMemoryCallRecorder,
)
from incident_platform.tools.executor import ToolRegistry


async def forbidden(context: RunContext, arguments: BaseModel) -> object:
    raise AssertionError("the process adapter cannot execute a tool")


DECLARATIONS = tuple(
    ToolDeclaration(name=name, version="1.0.0")
    for name in (
        "source.dt.retrieve",
        "source.sop.evaluate",
        "source.sop.missing",
    )
)


def registry() -> ToolRegistry:
    return ToolRegistry(source_tool_definition(d.name, forbidden) for d in DECLARATIONS)


def request(timeout: int = 5000) -> InferenceRequest:
    return InferenceRequest(
        call_id="local-call",
        context=RunContext(
            run_id="run", trace_id="trace", incident_id="incident", state_version=None, role=None
        ),
        model=MODEL,
        settings=GenerationSettings(
            settings_version=profile_settings_version(),
            temperature=0.0,
            top_p=None,
            max_output_tokens=32,
            seed=None,
        ),
        prompt=PromptReference(prompt_id="test", prompt_version="r1"),
        messages=(
            Message(role="system", content="test"),
            Message(role="user", content='{"within_run_tool_transcript":[]}'),
        ),
        allowed_tools=DECLARATIONS,
        timeout_ms=timeout,
    )


def adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str
) -> LocalToolTransformersAdapter:
    worker = tmp_path / "worker.py"
    worker.write_text(code)
    (tmp_path / "local_tool_transformers.py").write_text(
        "# Injected sibling provenance fixture, not live code.\n"
    )
    monkeypatch.setattr(_local_tool_worker, "__file__", str(worker))
    return LocalToolTransformersAdapter(
        python=Path(sys.executable),
        snapshot=tmp_path,
        registry=registry(),
        declarations=DECLARATIONS,
    )


REPLY = {
    "completion": "```json\n{}\n```",
    "input_tokens": 11,
    "output_tokens": 7,
    "generation_ms": 12,
    "finish_reason": "eos",
    "profile_version": PROFILE_VERSION,
}


SUCCESS = "import json,sys\njson.load(sys.stdin)\nprint(" + repr(json.dumps(REPLY)) + ")\n"


async def test_real_child_exact_text_usage_repeat_and_empty_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "must-not-reach-worker")
    worker = adapter(
        tmp_path, monkeypatch, "import os\nassert 'HF_TOKEN' not in os.environ\n" + SUCCESS
    )
    port = InferencePort(worker, limits=LIMITS)
    for _ in range(2):
        result = await port.invoke(request())
        assert result.status == "completed" and result.completion_text == REPLY["completion"]
        assert result.usage.input_tokens.value == 11 and result.usage.output_tokens.value == 7
        assert result.resolved_model == MODEL and not result.tool_requests
        assert not worker._active


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 1),
        ("top_p", 0.9),
        ("temperature", 0.7),
        ("temperature", None),
        ("max_output_tokens", None),
        ("max_output_tokens", 1537),
        ("settings_version", "other"),
    ],
)
async def test_unsupported_settings_reject_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    worker = adapter(tmp_path, monkeypatch, "raise AssertionError('must not dispatch')")
    req = request()
    req = req.model_copy(update={"settings": req.settings.model_copy(update={field: value})})
    with pytest.raises(InferenceRequestError):
        await InferencePort(worker, limits=LIMITS).invoke(req)
    assert not worker._active


async def test_tools_and_wrong_model_are_not_silently_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = adapter(tmp_path, monkeypatch, "raise AssertionError")
    for req in (
        request().model_copy(
            update={"allowed_tools": (ToolDeclaration(name="tool", version="r1"),)}
        ),
        request().model_copy(update={"model": MODEL.model_copy(update={"revision": "another"})}),
    ):
        with pytest.raises(InferenceRequestError):
            await InferencePort(worker, limits=LIMITS).invoke(req)


@pytest.mark.parametrize(
    "code",
    [
        "raise RuntimeError('secret worker failure')",
        "print('not json')",
        "print('x'*131073)",
        "print('{}')",
    ],
)
async def test_child_failures_are_safe_and_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
) -> None:
    worker = adapter(tmp_path, monkeypatch, code)
    result = await InferencePort(worker, limits=LIMITS).invoke(request())
    assert result.status == "provider_error" and result.completion_text is None
    assert "secret" not in result.model_dump_json() and not worker._active


async def _started(path: Path) -> int:
    async with asyncio.timeout(3):
        while not path.exists():
            await asyncio.sleep(0.005)
    return int(path.read_text())


async def _reaped(worker: LocalToolTransformersAdapter, pid: int) -> None:
    async with asyncio.timeout(3):
        while worker._active:
            await asyncio.sleep(0.005)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("cancel", [True, False])
async def test_timeout_cancellation_stop_actual_child_and_preserve_port_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    pid_file = tmp_path / "pid"
    code = f"import os,time,pathlib\npathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(30)"
    worker = adapter(tmp_path, monkeypatch, code)
    recorder = InMemoryCallRecorder()
    task = asyncio.create_task(
        InferencePort(worker, limits=LIMITS, recorder=recorder).invoke(
            request(5000 if cancel else 200)
        )
    )
    pid = await _started(pid_file)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert recorder.results[0].status == "cancelled"
    else:
        assert (await task).status == "timeout"
    await _reaped(worker, pid)


async def test_cancel_during_spawn_and_again_during_cleanup_does_not_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid_file = tmp_path / "pid"
    worker = adapter(
        tmp_path,
        monkeypatch,
        f"import os,time,pathlib\npathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(30)",
    )
    original = asyncio.create_subprocess_exec
    release = asyncio.Event()

    async def spawn(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        process = await original(*args, **kwargs)
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(worker.generate(request()))
    pid = await _started(pid_file)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await _reaped(worker, pid)


async def test_spawn_failure_resets_busy_and_does_not_leak_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = adapter(tmp_path, monkeypatch, SUCCESS)

    async def fail(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        raise OSError("private-path-secret")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail)
    result = await InferencePort(worker, limits=LIMITS).invoke(request())
    assert result.status == "provider_error" and not worker._active
    assert "private-path-secret" not in result.model_dump_json()


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_tokens", 0),
        ("input_tokens", 24577),
        ("output_tokens", 33),
        ("generation_ms", -1),
        ("finish_reason", "invented"),
        ("profile_version", "foreign"),
    ],
)
async def test_child_metadata_cannot_misreport_installed_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    reply = {**REPLY, field: value}
    worker = adapter(tmp_path, monkeypatch, "print(" + repr(json.dumps(reply)) + ")")
    result = await InferencePort(worker, limits=LIMITS).invoke(request())
    assert (
        result.status == "provider_error" and result.completion_text is None and not worker._active
    )


async def test_busy_adapter_rejects_without_starting_another_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.inference.port import ProviderError

    worker = adapter(tmp_path, monkeypatch, "raise AssertionError")
    worker._active = True
    with pytest.raises(ProviderError, match="provider error"):
        await worker.generate(request())
    assert worker._active


def test_constructor_requires_installed_local_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="interpreter"):
        LocalToolTransformersAdapter(
            python=tmp_path / "missing",
            snapshot=tmp_path,
            registry=registry(),
            declarations=DECLARATIONS,
        )


async def test_native_tool_request_preserves_completion_and_installed_version(
    tmp_path, monkeypatch
):
    raw = '<tool_call>{"name":"source.sop.evaluate","arguments":{"resource_id":"sop-main"}}</tool_call>'
    worker = adapter(
        tmp_path, monkeypatch, "print(" + repr(json.dumps({**REPLY, "completion": raw})) + ")"
    )
    result = await InferencePort(worker, limits=LIMITS).invoke(request())
    assert result.status == "completed" and result.completion_text == raw
    assert len(result.tool_requests) == 1
    assert result.tool_requests[0].name == "source.sop.evaluate"
    assert result.tool_requests[0].version == "1.0.0"
    assert json.loads(result.tool_requests[0].arguments_json) == {"resource_id": "sop-main"}


async def test_effective_rendering_identity_drift_rejected_before_child(tmp_path, monkeypatch):
    import pydantic

    worker = adapter(tmp_path, monkeypatch, "raise AssertionError('must not dispatch')")
    frozen = request()
    monkeypatch.setattr(pydantic, "__version__", "changed-runtime")
    with pytest.raises(InferenceRequestError):
        await InferencePort(worker, limits=LIMITS).invoke(frozen)
    assert not worker._active
