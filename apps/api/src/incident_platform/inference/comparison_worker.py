"""Send checked comparison messages to the installed model worker."""

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import AdapterResponse, InferenceRequest, ToolDeclaration
from incident_platform.inference.port import ProviderError
from incident_platform.inference.transformers_tool_adapter import (
    MAX_INPUT_CHARS,
    MAX_TIMEOUT_MS,
    MODEL,
    TransformersToolAdapter,
    _reject,
)
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.inference.transformers_tool_settings import (
    native_rendering_identity,
    tool_settings_id,
)
from incident_platform.tools.executor import ToolRegistry


class ComparisonWorkerMessages(TransformersToolCodec):
    """Use the common workflow's messages and the tools allowed for this call."""

    def payload(self, request: InferenceRequest) -> dict[str, JsonValue]:
        if (self._resolve() != self.tool_schema_json
                or any(tool not in self._declarations for tool in request.allowed_tools)):
            raise ValueError("The request needs the installed read-only tools.")
        if tuple(message.role for message in request.messages) != ("system", "user"):
            raise ValueError("The request needs instructions and a user message.")
        if not isinstance(strict_json_loads(request.messages[1].content), Mapping):
            raise TypeError("The user message needs a JSON object.")
        allowed = {tool.name for tool in request.allowed_tools}
        return {
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "tools": [tool for tool in json.loads(self.tool_schema_json) if tool["function"]["name"] in allowed],
        }


def comparison_worker_identity(
    registry: ToolRegistry, declarations: tuple[ToolDeclaration, ...],
) -> dict[str, JsonValue]:
    return {
        "worker": native_rendering_identity(registry, declarations),
        "comparison_messages": hash_bytes(Path(__file__).read_bytes()),
    }


class ComparisonWorkerAdapter(TransformersToolAdapter):
    """Keep the same worker checks and process cleanup for every workflow."""

    def __init__(
        self, *, python: Path, model_files: Path, registry: ToolRegistry,
        declarations: tuple[ToolDeclaration, ...],
    ) -> None:
        super().__init__(
            python=python, model_files=model_files, registry=registry, declarations=declarations,
        )
        self._codec = ComparisonWorkerMessages(registry, declarations)
        self._identity = comparison_worker_identity(registry, declarations)
        self._installed_paths = (self._python, self._model_files)
        self._installed_codec = self._codec
        self._child_cleanup: asyncio.Task[None] | None = None

    @property
    def settings_id(self) -> str:
        return tool_settings_id(self._identity)

    def input_size(self, request: InferenceRequest) -> int:
        checked = InferenceRequest.model_validate(copy_source_values(request))
        settings = checked.settings
        if (
            checked.model != MODEL or settings.settings_id != self.settings_id
            or (self._python, self._model_files) != self._installed_paths
            or self._codec is not self._installed_codec
            or self._identity != comparison_worker_identity(self._registry, self._declarations)
            or settings.temperature != 0.0 or settings.top_p is not None or settings.seed is not None
            or settings.max_output_tokens is None
            or not 1 <= settings.max_output_tokens <= _transformers_tool_worker.MAX_OUTPUT_TOKENS
            or checked.timeout_ms > MAX_TIMEOUT_MS or checked.input_size() > MAX_INPUT_CHARS
        ):
            _reject()
        try:
            rendered = json.dumps(self._codec.payload(checked), ensure_ascii=False)
        except (InvalidJsonError, TypeError, ValueError):
            _reject()
        size = max(checked.input_size(), len(rendered.encode()))
        if size > MAX_INPUT_CHARS:
            _reject()
        return size

    def _track_cleanup_task(self, cleanup: asyncio.Task[None]) -> None:
        super()._track_cleanup_task(cleanup)
        self._child_cleanup = cleanup

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        checked = InferenceRequest.model_validate(copy_source_values(request))
        cleanup = self._child_cleanup
        if cleanup is not None and (
            not cleanup.done() or cleanup.cancelled() or cleanup.exception() is not None
        ):
            raise ProviderError(provider_code="transformers-worker-busy", retryable=False)
        result = await super().generate(checked)
        # Check the request and worker settings again after the reply.
        self.input_size(checked)
        return result
