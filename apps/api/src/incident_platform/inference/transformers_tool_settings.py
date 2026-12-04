"""Identify the worker and its tool settings by their content."""

import platform
from pathlib import Path

import pydantic
import pydantic_core
import rfc8785
from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.inference import (
    _transformers_tool_worker,
    transformers_adapter,
    transformers_tool_messages,
)
from incident_platform.inference.model import ToolDeclaration
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.tools.executor import ToolRegistry


def native_rendering_identity(
    registry: ToolRegistry, declarations: tuple[ToolDeclaration, ...]
) -> dict[str, JsonValue]:
    """List the worker files, tools and settings checked before a model call."""
    files = {
        "worker": Path(_transformers_tool_worker.__file__),
        "worker_reply": Path(transformers_adapter.__file__),
        "tool_messages": Path(transformers_tool_messages.__file__),
        "identity": Path(__file__),
        "adapter": Path(__file__).with_name("transformers_tool_adapter.py"),
    }
    return {
        "python": platform.python_version(),
        "pydantic": pydantic.__version__,
        "pydantic_core": pydantic_core.__version__,
        "rfc8785": rfc8785.__version__,
        "worker_kind": _transformers_tool_worker.WORKER_KIND,
        "worker_python": _transformers_tool_worker.PYTHON_VERSION,
        "worker_packages": {k: v for k, v in _transformers_tool_worker.RUNTIME.items()},
        "model_file_sha256": {k: v for k, v in _transformers_tool_worker.MODEL_FILES.items()},
        "implementation_sha256": {k: hash_bytes(p.read_bytes()) for k, p in files.items()},
        "tool_schema_json": TransformersToolCodec(registry, declarations).tool_schema_json,
    }


def tool_settings_id(identity: dict[str, JsonValue]) -> str:
    return "sha256-" + hash_bytes(write_stable_json(identity))
