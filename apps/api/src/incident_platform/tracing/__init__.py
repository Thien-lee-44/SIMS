"""Bounded trace-v2 capture/inspection and opt-in inference; no provenance authority."""

from incident_platform.tracing.errors import TraceValidationError, normalize_location
from incident_platform.tracing.inference import InferenceTraceScope, TracedInferencePort
from incident_platform.tracing.loader import (
    dump_trace_record_v2,
    load_trace_record_v2_json,
    parse_trace_record_v2,
    trace_record_v2_json_bytes,
)
from incident_platform.tracing.model import TraceRecordV2
from incident_platform.tracing.session import ActionHandle, TraceSession

__all__ = [
    "ActionHandle",
    "InferenceTraceScope",
    "TraceRecordV2",
    "TraceSession",
    "TraceValidationError",
    "TracedInferencePort",
    "dump_trace_record_v2",
    "load_trace_record_v2_json",
    "normalize_location",
    "parse_trace_record_v2",
    "trace_record_v2_json_bytes",
]
