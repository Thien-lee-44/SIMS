"""Exact trace8 reader; earlier trace entrypoints remain exact and unchanged."""

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.tracing.model import TraceRecordV8


def load_observed_trace(raw: str | bytes) -> TraceRecordV8:
    return TraceRecordV8.model_validate(strict_json_loads(raw))
