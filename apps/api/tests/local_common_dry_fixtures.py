"""Test-only synthetic native-input capture; never a production receipt/archive."""

import json
from pathlib import Path

from incident_platform.experiments.local_common_profile import DECLARATIONS, transport_registry
from incident_platform.inference.local_tool_codec import LocalToolCodec
from incident_platform.inference.local_tool_identity import native_rendering_identity
from incident_platform.inference.model import InferenceRequest


def retain_scripted_inputs(
    destination: Path,
    *,
    producer: str,
    case: str,
    operations: tuple[str, ...],
    requests: tuple[InferenceRequest, ...],
) -> None:
    registry = transport_registry()
    codec = LocalToolCodec(registry, DECLARATIONS)
    document = {
        "scope": "synthetic_scripted_no_model_dry_inputs",
        "producer": producer,
        "production_authority": False,
        "model_calls_executed": 0,
        "test_verdict": "not_reported_here; consult the test result",
        "case": case,
        "operations": operations,
        "rendering_identity": native_rendering_identity(registry, DECLARATIONS),
        "requests": [r.model_dump(mode="json") for r in requests],
        "native_inputs": [codec.payload(r) for r in requests],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(destination)
