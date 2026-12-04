"""Check model worker processes with short Python programs."""

import asyncio
import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import BaseModel

from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.commands.check_model_installation import LIMITS as TEXT_LIMITS
from incident_platform.experiments.commands.check_model_installation import run_model_check
from incident_platform.experiments.inputs.model_tool_settings import LIMITS as TOOL_LIMITS
from incident_platform.experiments.inputs.model_tool_settings import installed_tool_settings_id
from incident_platform.experiments.storage.evidence_archive import (
    EVIDENCE_RESULT_KIND,
    check_evidence_run_archive,
)
from incident_platform.experiments.storage.publish_files import load_final_result
from incident_platform.inference import (
    _transformers_tool_worker,
    _transformers_worker,
    transformers_adapter,
    transformers_tool_adapter,
)
from incident_platform.inference.model import (
    CALL_CANCELLED,
    CALL_COMPLETED,
    CALL_PROVIDER_ERROR,
    CALL_TIMED_OUT,
    GenerationSettings,
    InferenceRequest,
    Message,
    PromptReference,
    RunContext,
    SourceToolKind,
    ToolDeclaration,
)
from incident_platform.inference.port import (
    InferenceLimits,
    InferencePort,
    InferenceRequestError,
    InMemoryCallRecorder,
    ProviderError,
)
from incident_platform.inference.transformers_adapter import TransformersAdapter, text_settings_id
from incident_platform.inference.transformers_tool_adapter import TransformersToolAdapter
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.source_contracts import source_tool_definition


async def forbidden(context: RunContext, arguments: BaseModel) -> object:
    raise AssertionError("the process adapter cannot execute a tool")


DECLARATIONS = tuple(
    ToolDeclaration(name=name, source_kind=SourceToolKind.INCIDENT)
    for name in (
        DIGITAL_TWIN_SOURCE_TOOL,
        SOP_CHECK_TOOL,
        SOP_MISSING_FACTS_TOOL,
    )
)


def registry() -> ToolRegistry:
    return ToolRegistry(source_tool_definition(d.name, forbidden) for d in DECLARATIONS)



@dataclass(frozen=True)
class WorkerKind:
    handles_tools: bool
    limits: InferenceLimits
    max_input_tokens: int
    max_output_tokens: int


TEXT_WORKER = WorkerKind(False, TEXT_LIMITS, 4096, 256)
TOOL_WORKER = WorkerKind(True, TOOL_LIMITS, 24576, 1536)


@pytest.fixture(params=[TEXT_WORKER, TOOL_WORKER], ids=["text_model", "model_with_tools"])
def worker_kind(request: pytest.FixtureRequest) -> WorkerKind:
    return request.param


def make_request(kind: WorkerKind, timeout: int = 5000) -> InferenceRequest:
    if kind.handles_tools:
        model = transformers_tool_adapter.MODEL
        settings_id = installed_tool_settings_id()
        messages = (
            Message(role="system", content="test"),
            Message(role="user", content='{"within_run_tool_transcript":[]}'),
        )
        tools = DECLARATIONS
    else:
        model = transformers_adapter.MODEL
        settings_id = text_settings_id()
        messages = (Message(role="user", content="test"),)
        tools = ()
    return InferenceRequest(
        call_id="model_call",
        context=RunContext(
            run_id="run", trace_id="trace", incident_id="incident", state_version=None, role=None,
        ),
        model=model,
        settings=GenerationSettings(
            settings_id=settings_id, temperature=0.0, top_p=None,
            max_output_tokens=32, seed=None,
        ),
        prompt=PromptReference(prompt_id="check_reply", instruction_set="sample_text"),
        messages=messages, allowed_tools=tools, timeout_ms=timeout,
    )


def open_adapter(kind: WorkerKind, python: Path, model_files: Path):
    if kind.handles_tools:
        return TransformersToolAdapter(
            python=python, model_files=model_files, registry=registry(), declarations=DECLARATIONS,
        )
    return TransformersAdapter(python=python, model_files=model_files)


def build_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: WorkerKind, code: str):
    worker = tmp_path / "worker.py"
    worker.write_text(code)
    worker_module = _transformers_tool_worker if kind.handles_tools else _transformers_worker
    adapter_module = transformers_tool_adapter if kind.handles_tools else transformers_adapter
    (tmp_path / (adapter_module.__name__.split(".")[-1] + ".py")).write_text(
        "# Stand-in file used to check the adapter identity.\n"
    )
    monkeypatch.setattr(worker_module, "__file__", str(worker))
    return open_adapter(kind, Path(sys.executable), tmp_path)


def sample_reply(kind: WorkerKind) -> dict[str, str | int]:
    worker_module = _transformers_tool_worker if kind.handles_tools else _transformers_worker
    return {
        "completion": "```json\n{}\n```", "input_tokens": 11, "output_tokens": 7,
        "generation_ms": 12, "finish_reason": "eos",
        "worker_kind": worker_module.WORKER_KIND,
    }


def reply_code(reply: dict[str, str | int]) -> str:
    return "print(" + repr(json.dumps(reply)) + ")\n"


def success_reply(kind: WorkerKind) -> str:
    fields = {"model_files", "messages", "max_new_tokens"}
    if kind.handles_tools:
        fields.add("tools")
    return (
        "import json,sys\n"
        "assert sys.flags.isolated\n"
        f"assert set(json.load(sys.stdin)) == {fields!r}\n"
        + reply_code(sample_reply(kind))
    )

async def test_worker_keeps_reply_and_counts_without_inheriting_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "must-not-reach-worker")
    worker = build_worker(
        tmp_path, monkeypatch, worker_kind, "import os\nassert 'HF_TOKEN' not in os.environ\n" + success_reply(worker_kind)
    )
    port = InferencePort(worker, limits=worker_kind.limits)
    model_request = make_request(worker_kind)
    for _ in range(2):
        result = await port.invoke(model_request)
        assert result.status == CALL_COMPLETED and result.completion_text == sample_reply(worker_kind)["completion"]
        assert result.usage.input_tokens.value == 11 and result.usage.output_tokens.value == 7
        assert result.resolved_model == model_request.model and not result.tool_requests
        assert not worker._active


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 1),
        ("top_p", 0.9),
        ("temperature", 0.7),
        ("temperature", None),
        ("max_output_tokens", None),
        pytest.param("max_output_tokens", "above-limit", id="output-limit"),
        ("settings_id", "other"),
    ],
)
async def test_worker_rejects_unsupported_settings_before_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
    field: str,
    value: object,
) -> None:
    worker = build_worker(tmp_path, monkeypatch, worker_kind, "raise AssertionError('must not dispatch')")
    req = make_request(worker_kind)
    if value == "above-limit":
        value = worker_kind.max_output_tokens + 1
    req = req.model_copy(update={"settings": req.settings.model_copy(update={field: value})})
    with pytest.raises(InferenceRequestError):
        await InferencePort(worker, limits=worker_kind.limits).invoke(req)
    assert not worker._active


async def test_worker_rejects_wrong_tools_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
) -> None:
    worker = build_worker(tmp_path, monkeypatch, worker_kind, "raise AssertionError")
    model_request = make_request(worker_kind)
    for req in (
        model_request.model_copy(
            update={"allowed_tools": (ToolDeclaration(name="read_sensor", source_kind=SourceToolKind.CASE),)}
        ),
        model_request.model_copy(update={"model": model_request.model.model_copy(update={"revision": "another"})}),
    ):
        with pytest.raises(InferenceRequestError):
            await InferencePort(worker, limits=worker_kind.limits).invoke(req)


@pytest.mark.parametrize(
    "code",
    [
        "raise RuntimeError('secret worker failure')",
        "print('not json')",
        "print('x'*131073)",
        "print('{}')",
    ],
)
async def test_worker_error_hides_private_text_and_closes_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
    code: str,
) -> None:
    worker = build_worker(tmp_path, monkeypatch, worker_kind, code)
    result = await InferencePort(worker, limits=worker_kind.limits).invoke(make_request(worker_kind))
    assert result.status == CALL_PROVIDER_ERROR and result.completion_text is None
    assert "secret" not in result.model_dump_json() and not worker._active


async def test_worker_with_a_full_output_pipe_can_stop(worker_kind: WorkerKind) -> None:
    adapter_module = transformers_tool_adapter if worker_kind.handles_tools else transformers_adapter
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", "import os\nwhile True: os.write(1, bytes(65536))",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, start_new_session=True,
    )
    assert process.stdout is not None
    try:
        # Wait until the reader has stopped draining the pipe so the old hang is repeatable.
        async with asyncio.timeout(2):
            while not process.stdout._paused:
                await asyncio.sleep(0.001)
        async with asyncio.timeout(1):
            await adapter_module._stop(process)
        assert process.returncode == -signal.SIGKILL
        assert process.stdout.at_eof()
    finally:
        if process.returncode is None:
            process.kill()
        await process.communicate()


async def wait_for_child(path: Path) -> int:
    async with asyncio.timeout(3):
        while True:
            try:
                child_id = path.read_text()
            except FileNotFoundError:
                child_id = ""
            if child_id:
                return int(child_id)
            await asyncio.sleep(0.005)


async def check_child_has_stopped(worker: TransformersAdapter | TransformersToolAdapter, pid: int) -> None:
    async with asyncio.timeout(3):
        while worker._active:
            await asyncio.sleep(0.005)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.parametrize("cancel", [True, False])
async def test_timeout_or_cancel_stops_worker_and_keeps_call_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
    cancel: bool,
) -> None:
    pid_file = tmp_path / "pid"
    code = f"import os,time,pathlib\npathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(30)"
    worker = build_worker(tmp_path, monkeypatch, worker_kind, code)
    recorder = InMemoryCallRecorder()
    task = asyncio.create_task(
        InferencePort(worker, limits=worker_kind.limits, recorder=recorder).invoke(
            make_request(worker_kind, 5000 if cancel else 200)
        )
    )
    pid = await wait_for_child(pid_file)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert recorder.results[0].status == CALL_CANCELLED
    else:
        assert (await task).status == CALL_TIMED_OUT
    await check_child_has_stopped(worker, pid)


async def test_cancel_during_start_and_cleanup_leaves_no_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
) -> None:
    pid_file = tmp_path / "pid"
    worker = build_worker(
        tmp_path,
        monkeypatch,
        worker_kind,
        f"import os,time,pathlib\npathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(30)",
    )
    original = asyncio.create_subprocess_exec
    release = asyncio.Event()

    async def spawn(*args: str, **kwargs: object) -> asyncio.subprocess.Process:
        process = await original(*args, **kwargs)
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(worker.generate(make_request(worker_kind)))
    try:
        pid = await wait_for_child(pid_file)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await check_child_has_stopped(worker, pid)


async def test_start_error_clears_busy_and_hides_private_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
) -> None:
    worker = build_worker(tmp_path, monkeypatch, worker_kind, success_reply(worker_kind))

    async def fail(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        raise OSError("private-path-secret")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail)
    result = await InferencePort(worker, limits=worker_kind.limits).invoke(make_request(worker_kind))
    assert result.status == CALL_PROVIDER_ERROR and not worker._active
    assert "private-path-secret" not in result.model_dump_json()


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_tokens", 0),
        pytest.param("input_tokens", "above-limit", id="input-limit"),
        ("output_tokens", 33),
        ("generation_ms", -1),
        ("finish_reason", "invented"),
        ("worker_kind", "unknown_worker"),
        ("worker_kind", None),
    ],
)
async def test_worker_rejects_invalid_reply_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind, field: str, value: object
) -> None:
    if value == "above-limit":
        value = worker_kind.max_input_tokens + 1
    if field == "worker_kind" and value == "unknown_worker":
        other = _transformers_worker if worker_kind.handles_tools else _transformers_tool_worker
        value = other.WORKER_KIND
    reply = {**sample_reply(worker_kind), field: value}
    worker = build_worker(tmp_path, monkeypatch, worker_kind, reply_code(reply))
    result = await InferencePort(worker, limits=worker_kind.limits).invoke(make_request(worker_kind))
    assert (
        result.status == CALL_PROVIDER_ERROR and result.completion_text is None and not worker._active
    )


async def test_busy_worker_rejects_a_second_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_kind: WorkerKind,
) -> None:
    worker = build_worker(tmp_path, monkeypatch, worker_kind, "raise AssertionError")
    worker._active = True
    with pytest.raises(ProviderError, match="provider error"):
        await worker.generate(make_request(worker_kind))
    assert worker._active


def test_worker_requires_an_installed_interpreter(tmp_path: Path, worker_kind: WorkerKind) -> None:
    with pytest.raises(ValueError, match="supply a Python executable"):
        open_adapter(worker_kind, tmp_path / "missing", tmp_path)



async def test_model_installation_check_saves_invalid_output_and_unknown_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_worker(tmp_path, monkeypatch, TEXT_WORKER, success_reply(TEXT_WORKER))
    output = tmp_path / "smoke"
    scenarios = Path(__file__).resolve().parents[4] / "scenarios"
    await run_model_check(
        scenarios=scenarios, python=Path(sys.executable), model_files=tmp_path, output=output
    )
    bundle = output / "bundle"
    assert load_final_result(
        bundle, expected_kind=EVIDENCE_RESULT_KIND, expected_entry="manifest.json",
    ) is not None
    manifest = check_evidence_run_archive(bundle)
    assert len(manifest.runs) == 2 and not manifest.missing_or_unexecuted
    for name in manifest.runs:
        record = json.loads((output / "bundle" / name).read_bytes())
        assert record["failure_class"] == "invalid_output"
        assert record["usage"]["provider_cost"]["amount"] is None
        assert record["usage"]["llm_calls"]["value"] == 1
        raw = output / "bundle" / record["artifact_refs"]["raw_output"]
        assert raw.read_text() == sample_reply(TEXT_WORKER)["completion"]


async def test_tool_worker_keeps_reply_and_source_kind(
    tmp_path, monkeypatch
):
    raw = '<tool_call>{"name":"source.sop.evaluate","arguments":{"resource_id":"sop-main"}}</tool_call>'
    worker = build_worker(
        tmp_path, monkeypatch, TOOL_WORKER, reply_code({**sample_reply(TOOL_WORKER), "completion": raw})
    )
    result = await InferencePort(worker, limits=TOOL_LIMITS).invoke(make_request(TOOL_WORKER))
    assert result.status == CALL_COMPLETED and result.completion_text == raw
    assert len(result.tool_requests) == 1
    assert result.tool_requests[0].name == SOP_CHECK_TOOL
    assert result.tool_requests[0].source_kind is SourceToolKind.INCIDENT
    assert json.loads(result.tool_requests[0].arguments_json) == {"resource_id": "sop-main"}


async def test_tool_worker_rejects_a_changed_app_runtime_before_start(tmp_path, monkeypatch):
    import pydantic

    worker = build_worker(tmp_path, monkeypatch, TOOL_WORKER, "raise AssertionError")
    saved_request = make_request(TOOL_WORKER)
    monkeypatch.setattr(pydantic, "__version__", "changed-runtime")
    with pytest.raises(InferenceRequestError):
        await InferencePort(worker, limits=TOOL_LIMITS).invoke(saved_request)
    assert not worker._active


@pytest.mark.parametrize("change", ["changed_code", "missing_file"])
async def test_text_worker_rejects_changed_files_after_settings_are_saved(tmp_path, monkeypatch, change):
    worker = build_worker(tmp_path, monkeypatch, TEXT_WORKER, success_reply(TEXT_WORKER))
    saved_request = make_request(TEXT_WORKER)
    worker_path = Path(_transformers_worker.__file__)
    if change == "missing_file":
        worker_path.unlink()
    else:
        worker_path.write_text("raise AssertionError('worker must stay stopped')")
    with pytest.raises(InferenceRequestError):
        await InferencePort(worker, limits=TEXT_LIMITS).invoke(saved_request)
    assert not worker._active
