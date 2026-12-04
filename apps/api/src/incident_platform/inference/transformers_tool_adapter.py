"""Opt-in, one-process-per-call CPU inference. No optional SDK is imported here."""

import asyncio
import json
import os
import signal
from pathlib import Path

from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import (
    INFERENCE_REQUEST_INVALID,
    SETTING_NAMES,
    AdapterResponse,
    EffectiveSetting,
    InferenceRequest,
    Measurement,
    ModelIdentity,
    ToolDeclaration,
    Usage,
)
from incident_platform.inference.port import InferenceRequestError, ProviderError
from incident_platform.inference.transformers_adapter import WorkerReply
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.inference.transformers_tool_settings import (
    native_rendering_identity,
    tool_settings_id,
)
from incident_platform.tools.executor import ToolRegistry

MODEL = ModelIdentity(
    provider="transformers-worker",
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    revision_status="pinned",
)
MAX_INPUT_CHARS = 100000
MAX_TIMEOUT_MS = 120000
MAX_RESPONSE_BYTES = 131072


def _reject() -> None:
    raise InferenceRequestError(
        (
            ContractViolation(
                INFERENCE_REQUEST_INVALID, (), "request does not match the installed model and tool settings"
            ),
        )
    )


def native_input_size(
    request: InferenceRequest, *, registry: ToolRegistry,
    declarations: tuple[ToolDeclaration, ...], codec: TransformersToolCodec,
    rendering: dict[str, JsonValue],
) -> int:
    """Check the request before starting the worker. The worker limits token count."""
    if (
        request.model != MODEL
        or request.settings.settings_id != tool_settings_id(rendering)
        or native_rendering_identity(registry, declarations) != rendering
        or request.settings.temperature != 0.0
        or request.settings.top_p is not None
        or request.settings.seed is not None
        or request.settings.max_output_tokens is None
        or not (
            1 <= request.settings.max_output_tokens <= _transformers_tool_worker.MAX_OUTPUT_TOKENS
        )
        or request.timeout_ms > MAX_TIMEOUT_MS
        or request.input_size() > MAX_INPUT_CHARS
    ):
        _reject()
    try:
        expanded = json.dumps(codec.payload(request), ensure_ascii=False)
    except (InvalidJsonError, ValueError, TypeError):
        _reject()
    if len(expanded) > MAX_INPUT_CHARS:
        _reject()
    return max(request.input_size(), len(expanded))


async def _stop(process: asyncio.subprocess.Process) -> None:
    try:
        # A child of the worker can still hold the pipe after the worker exits.
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    # A full stdout pipe can delay process exit until we read the bytes left in it.
    await process.communicate()


class TransformersToolAdapter:
    """Run one model process per call with the installed tool list."""

    provider = "transformers-worker"

    def __init__(
        self,
        *,
        python: Path,
        model_files: Path,
        registry: ToolRegistry,
        declarations: tuple[ToolDeclaration, ...],
    ) -> None:
        if os.name != "posix":
            raise ValueError("The model worker needs support for process groups.")
        if not python.is_file() or not model_files.is_dir():
            raise ValueError("supply a Python executable and a folder with model files")
        self._python = python.absolute()
        self._model_files = model_files.resolve()
        self._active = False
        self._registry, self._declarations = registry, declarations
        self._codec = TransformersToolCodec(registry, declarations)
        self._rendering = native_rendering_identity(registry, declarations)

    @property
    def settings_id(self) -> str:
        return tool_settings_id(self._rendering)

    @property
    def tool_schema_json(self) -> str:
        return self._codec.tool_schema_json

    async def _cleanup(self, launch: asyncio.Task[asyncio.subprocess.Process] | None) -> None:
        try:
            if launch is not None:
                try:
                    process = await launch
                except OSError:
                    return  # Creation failed; the original await propagates that failure.
                await _stop(process)
        finally:
            self._active = False

    def _track_cleanup_task(self, cleanup: asyncio.Task[None]) -> None:
        """Read cleanup errors even when the caller stops waiting."""
        cleanup.add_done_callback(lambda task: None if task.cancelled() else task.exception())

    def input_size(self, request: InferenceRequest) -> int:
        return native_input_size(request, registry=self._registry,
                                 declarations=self._declarations, codec=self._codec,
                                 rendering=self._rendering)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        checked = InferenceRequest.model_validate(request)
        self.input_size(checked)
        maximum = checked.settings.max_output_tokens
        assert maximum is not None  # Admission requires an explicit output budget.
        if self._active:
            raise ProviderError(provider_code="transformers-worker-busy", retryable=False)
        self._active = True
        process: asyncio.subprocess.Process | None = None
        launch: asyncio.Task[asyncio.subprocess.Process] | None = None
        try:
            payload = json.dumps(
                {
                    "model_files": str(self._model_files),
                    **self._codec.payload(checked),
                    "max_new_tokens": checked.settings.max_output_tokens,
                }
            ).encode()
            # No inherited credentials, Python path, model cache overrides or network configuration.
            environment = {
                "PATH": os.defpath,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    str(self._python),
                    "-I",
                    str(Path(_transformers_tool_worker.__file__).resolve()),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=environment,
                    start_new_session=True,
                )
            )
            process = await asyncio.shield(launch)
            assert process.stdin is not None and process.stdout is not None
            async with asyncio.timeout(checked.timeout_ms / 1000):
                process.stdin.write(payload)
                await process.stdin.drain()
                process.stdin.close()
            # A read can return fewer bytes than requested. Keep reading up to the byte limit.
                chunks = bytearray()
                while chunk := await process.stdout.read(
                    min(8192, MAX_RESPONSE_BYTES + 1 - len(chunks))
                ):
                    chunks.extend(chunk)
                    if len(chunks) > MAX_RESPONSE_BYTES:
                        raise ProviderError(
                            provider_code="transformers-reply-too-large", retryable=False
                        )
                if await process.wait() != 0:
                    raise ProviderError(provider_code="transformers-worker-failed", retryable=False)
            reply = WorkerReply.model_validate(strict_json_loads(bytes(chunks)))
            if (
                reply.worker_kind != _transformers_tool_worker.WORKER_KIND
                or not 1 <= reply.input_tokens <= _transformers_tool_worker.MAX_INPUT_TOKENS
                or not 0 <= reply.output_tokens <= maximum
                or reply.generation_ms < 0
                or reply.finish_reason not in ("eos", "length")
            ):
                raise ProviderError(provider_code="transformers-reply-invalid", retryable=False)
            return AdapterResponse(
                resolved_model=MODEL,
                effective_settings=tuple(
                    EffectiveSetting(
                        name=name,
                        requested=checked.settings.requested(name),
                        effective=checked.settings.requested(name),
                        status="not_requested"
                        if checked.settings.requested(name) is None
                        else "applied",
                        reason=None,
                    )
                    for name in SETTING_NAMES
                ),
                completion_text=reply.completion,
                tool_requests=self._codec.proposals(reply.completion),
                finish_reason=reply.finish_reason,
                usage=Usage(
                    input_tokens=Measurement.reported(reply.input_tokens),
                    output_tokens=Measurement.reported(reply.output_tokens),
                    provider_latency_ms=Measurement.reported(reply.generation_ms),
                ),
            )
        finally:
            # Even cancellation during subprocess creation cannot orphan the eventual child.
            cleanup = asyncio.create_task(self._cleanup(launch))
            self._track_cleanup_task(cleanup)
            await asyncio.shield(cleanup)
