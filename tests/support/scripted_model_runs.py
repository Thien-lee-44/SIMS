"""Build sample input records from scripted model replies."""

import json
from pathlib import Path

from incident_platform.experiments.inputs.model_tool_settings import (
    transport_registry,
)
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.inference.transformers_tool_settings import (
    native_rendering_identity,
)
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS


def save_scripted_inputs(
    destination: Path,
    *,
    producer: str,
    case: str,
    operations: tuple[str, ...],
    requests: tuple[InferenceRequest, ...],
) -> None:
    registry = transport_registry()
    codec = TransformersToolCodec(registry, SOURCE_TOOL_DECLARATIONS)
    document = {
        "scope": "synthetic_scripted_no_model_dry_inputs",
        "producer": producer,
        "production_authority": False,
        "model_calls_executed": 0,
        "test_verdict": "not_reported_here; consult the test result",
        "case": case,
        "operations": operations,
        "rendering_identity": native_rendering_identity(registry, SOURCE_TOOL_DECLARATIONS),
        "requests": [r.model_dump(mode="json") for r in requests],
        "native_inputs": [codec.payload(r) for r in requests],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(destination)
