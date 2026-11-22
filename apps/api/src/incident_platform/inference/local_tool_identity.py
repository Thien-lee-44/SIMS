"""Content-addressed existing settings-version value for the native local profile."""

import platform
from hashlib import sha256
from pathlib import Path

import pydantic
import pydantic_core
import rfc8785
from pydantic import JsonValue

from incident_platform.inference import _local_tool_worker, local_tool_codec
from incident_platform.inference.local_tool_codec import CODEC_VERSION, LocalToolCodec
from incident_platform.inference.model import ToolDeclaration
from incident_platform.tools.executor import ToolRegistry


def native_rendering_identity(
    registry: ToolRegistry, declarations: tuple[ToolDeclaration, ...]
) -> dict[str, JsonValue]:
    """Complete effective native input identity, not a new artifact or authority grant."""
    files = {
        "worker": Path(_local_tool_worker.__file__),
        "codec": Path(local_tool_codec.__file__),
        "identity": Path(__file__),
        "adapter": Path(__file__).with_name("local_tool_transformers.py"),
    }
    return {
        "python": platform.python_version(),
        "pydantic": pydantic.__version__,
        "pydantic_core": pydantic_core.__version__,
        "rfc8785": rfc8785.__version__,
        "codec": CODEC_VERSION,
        "worker_profile": _local_tool_worker.PROFILE_VERSION,
        "worker_python": "3.12.14",
        "worker_packages": {k: v for k, v in _local_tool_worker.RUNTIME.items()},
        "model_file_sha256": {k: v for k, v in _local_tool_worker.MODEL_FILES.items()},
        "implementation_sha256": {k: sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
        "tool_schema_json": LocalToolCodec(registry, declarations).tool_schema_json,
    }


def native_settings_version(identity: dict[str, JsonValue]) -> str:
    # Same RFC8785 + SHA256 content-addressed resource-version convention as
    # existing common tool/policy factors; config5 hash projections are unchanged.
    return "qwen15b-tools-r1-sha256-" + sha256(rfc8785.dumps(identity)).hexdigest()
