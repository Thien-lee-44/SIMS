"""New opt-in projection installation over the unchanged bounded local worker."""

import asyncio
import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import rfc8785
from pydantic import JsonValue

from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.local_tool_identity import native_rendering_identity
from incident_platform.inference.local_tool_transformers import (
    MAX_INPUT_CHARS,
    MAX_OUTPUT_TOKENS,
    MAX_TIMEOUT_MS,
    MODEL,
    LocalToolTransformersAdapter,
    _reject,
)
from incident_platform.inference.model import AdapterResponse, InferenceRequest, ToolDeclaration
from incident_platform.inference.shared_native_codec import (
    CODEC_VERSION,
    InstalledProjection,
    SharedNativeCodec,
)
from incident_platform.tools.executor import ToolRegistry


def shared_rendering_identity(registry: ToolRegistry, catalog: tuple[ToolDeclaration, ...],
                              projections: tuple[InstalledProjection, ...]) -> dict[str, JsonValue]:
    selected = tuple(InstalledProjection.model_validate(source_snapshot(p)) for p in projections)
    if not selected or len({p.projection_id for p in selected}) != len(selected):
        raise ValueError("distinct installed projection identities required")
    for projection in selected:
        SharedNativeCodec(registry, catalog, projection)
    return {
        "base_runtime": native_rendering_identity(registry, catalog),
        "codec": CODEC_VERSION,
        "projections": [p.model_dump(mode="json") for p in selected],
        "implementation_sha256": {
            name: sha256(path.read_bytes()).hexdigest() for name, path in {
                "adapter": Path(__file__),
                "codec": Path(__file__).with_name("shared_native_codec.py"),
                "verifier": Path(__file__).parents[1] / "output" / "neutral_verifier.py",
            }.items()
        },
    }


def shared_settings_version(identity: dict[str, JsonValue]) -> str:
    return "shared-native-r1-sha256-" + sha256(rfc8785.dumps(identity)).hexdigest()


def shared_native_input_size(request: InferenceRequest, *, registry: ToolRegistry,
                             catalog: tuple[ToolDeclaration, ...],
                             projections: tuple[InstalledProjection, ...], projection_id: str,
                             identity: dict[str, JsonValue]) -> int:
    """Portable admission/sizing only; never constructs a worker or loads a tokenizer."""
    request = InferenceRequest.model_validate(source_snapshot(request))
    if (rfc8785.dumps(shared_rendering_identity(registry, catalog, projections)) != rfc8785.dumps(identity)
        or request.model != MODEL or request.settings.settings_version != shared_settings_version(identity)
        or request.settings.temperature != 0.0 or request.settings.top_p is not None
        or request.settings.seed is not None or request.settings.max_output_tokens is None
        or not 1 <= request.settings.max_output_tokens <= MAX_OUTPUT_TOKENS
        or request.timeout_ms > MAX_TIMEOUT_MS or request.input_size() > MAX_INPUT_CHARS):
        _reject()
    selected = [p for p in projections if p.projection_id == projection_id]
    if len(selected) != 1:
        _reject()
    try:
        expanded = json.dumps(SharedNativeCodec(registry, catalog, selected[0]).payload(request), ensure_ascii=False)
    except (InvalidJsonError, ValueError, TypeError):
        _reject()
    if len(expanded) > MAX_INPUT_CHARS:
        _reject()
    return max(request.input_size(), len(expanded))


class SharedNativeAdapter(LocalToolTransformersAdapter):
    """An installed call capability, never selected from untrusted message contents.

    All modes share the full catalog/settings identity; actual subsets remain recorded
    in each original request. Process execution/cleanup and worker bytes are inherited.
    """

    def __init__(self, *, python: Path, snapshot: Path, registry: ToolRegistry,
                 catalog: tuple[ToolDeclaration, ...], projections: tuple[InstalledProjection, ...],
                 projection_id: str) -> None:
        super().__init__(python=python, snapshot=snapshot, registry=registry, declarations=catalog)
        self._projections = tuple(InstalledProjection.model_validate(source_snapshot(p)) for p in projections)
        self._shared_identity = shared_rendering_identity(registry, catalog, self._projections)
        self._shared_identity_bytes = rfc8785.dumps(self._shared_identity)
        selected = [p for p in self._projections if p.projection_id == projection_id]
        if len(selected) != 1:
            raise ValueError("one installed projection selection required")
        self._codec = SharedNativeCodec(registry, catalog, selected[0])
        self._installed_codec = self._codec
        self._installed_paths = (self._python, self._snapshot)
        self._projection_id = projection_id

    @property
    def settings_version(self) -> str:
        return shared_settings_version(self._shared_identity)

    def input_size(self, request: InferenceRequest) -> int:
        if (self._codec is not self._installed_codec
            or (self._python, self._snapshot) != self._installed_paths
            or rfc8785.dumps(self._shared_identity) != self._shared_identity_bytes):
            _reject()
        self._codec.payload(request)
        return shared_native_input_size(request, registry=self._registry, catalog=self._declarations,
            projections=self._projections, projection_id=self._projection_id, identity=self._shared_identity)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        selected = InferenceRequest.model_validate(source_snapshot(request))
        result = await super().generate(selected)
        # Retain actual invocation accounting through the port; drift discards its content.
        self.input_size(selected)
        return result


class _DispatchNativeCapability(SharedNativeAdapter):
    """Retain the actual child-cleanup lifetime, including detached shield cleanup."""

    _dispatch_cleanup: asyncio.Task[None] | None = None

    def _retain_cleanup(self, cleanup: asyncio.Task[None]) -> None:
        super()._retain_cleanup(cleanup)
        self._dispatch_cleanup = cleanup

    def release_after_cleanup(self, release: Callable[[], None]) -> None:
        cleanup = self._dispatch_cleanup
        if cleanup is None:
            # Admission failed before the base adapter acquired any child lifetime.
            release()
            return

        def completed(task: asyncio.Task[None]) -> None:
            # Failed/cancelled cleanup is not proof that the owned child has stopped.
            if not task.cancelled() and task.exception() is None:
                release()

        if cleanup.done():
            completed(cleanup)
        else:
            cleanup.add_done_callback(completed)


class SharedNativeDispatcher:
    """Sealed per-attempt transport for application-owned role/prompt selections.

    Selection is not authorization: the selected adapter still validates the entire
    detached request. All capabilities share one rendering identity and one active
    child bound. No response content can select another projection or trigger a call.
    """

    __slots__ = ("_active", "_adapters", "_keys", "_settings_version")
    provider = "local-transformers"

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("shared native dispatch installation is sealed")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("shared native dispatch installation is sealed")

    def __init__(self, *, python: Path, snapshot: Path, registry: ToolRegistry,
                 catalog: tuple[ToolDeclaration, ...],
                 projections: tuple[InstalledProjection, ...]) -> None:
        selected = tuple(InstalledProjection.model_validate(source_snapshot(p)) for p in projections)
        declarations = tuple(ToolDeclaration.model_validate(source_snapshot(d)) for d in catalog)
        identity = shared_rendering_identity(registry, declarations, selected)
        keys = tuple((p.role, p.prompt.prompt_id, p.prompt.prompt_version) for p in selected)
        if len(set(keys)) != len(keys):
            raise ValueError("native dispatch requires unique installed role/prompt selections")
        self._keys = keys
        self._settings_version = shared_settings_version(identity)
        self._adapters = tuple(_DispatchNativeCapability(
            python=python, snapshot=snapshot, registry=registry, catalog=declarations,
            projections=selected, projection_id=p.projection_id,
        ) for p in selected)
        if any(adapter.settings_version != self._settings_version for adapter in self._adapters):
            raise ValueError("native capabilities differ from the installed shared identity")
        self._active = False

    @property
    def settings_version(self) -> str:
        return self._settings_version

    def _select(self, request: InferenceRequest) -> _DispatchNativeCapability:
        key = (request.context.role, request.prompt.prompt_id, request.prompt.prompt_version)
        if key not in self._keys or request.settings.settings_version != self._settings_version:
            _reject()
        adapter = self._adapters[self._keys.index(key)]
        if adapter.settings_version != self._settings_version:
            _reject()
        return adapter

    def input_size(self, request: InferenceRequest) -> int:
        selected = InferenceRequest.model_validate(source_snapshot(request))
        return self._select(selected).input_size(selected)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        from incident_platform.inference.port import ProviderError

        selected = InferenceRequest.model_validate(source_snapshot(request))
        adapter = self._select(selected)
        adapter.input_size(selected)
        if self._active:
            raise ProviderError(provider_code="local-worker-busy", retryable=False)
        object.__setattr__(self, "_active", True)
        try:
            result = await adapter.generate(selected)
            # Recheck installed resources after the await, without parsing/repairing content.
            self._select(selected).input_size(selected)
            return result
        finally:
            # Cancellation may end the coroutine while shielded cleanup still owns a child.
            adapter.release_after_cleanup(lambda: object.__setattr__(self, "_active", False))
