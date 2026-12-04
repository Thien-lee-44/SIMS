"""Read and write action traces with the checks for their saved format."""

import json
from typing import cast

from pydantic import JsonValue

from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.model import (
    BasicRunTrace,
    FiveRoleTrace,
    ModelBenchmarkTrace,
    RawAndStateTrace,
    SourceToolTrace,
)


def parse_basic_run_trace(artifact: object) -> BasicRunTrace:
    """Inspect original source attributes; never silently drop unregistered metadata."""
    return BasicRunTrace.model_validate(artifact)


def load_basic_run_trace_json(raw: str | bytes) -> BasicRunTrace:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_basic_run_trace(document)


def dump_basic_run_trace(artifact: BasicRunTrace) -> dict[str, JsonValue]:
    """Revalidate source, including unchecked copies/nested subclasses, before export."""
    parsed = parse_basic_run_trace(artifact)
    return cast(dict[str, JsonValue], parsed.model_dump(mode="json"))


def basic_run_trace_json_bytes(artifact: BasicRunTrace) -> bytes:
    return json.dumps(
        dump_basic_run_trace(artifact), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse_raw_and_state_trace(artifact: object) -> RawAndStateTrace:
    return RawAndStateTrace.model_validate(artifact)


def load_raw_and_state_trace_json(raw: str | bytes) -> RawAndStateTrace:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_raw_and_state_trace(document)


def dump_raw_and_state_trace(artifact: RawAndStateTrace) -> dict[str, JsonValue]:
    parsed = parse_raw_and_state_trace(artifact)
    return cast(dict[str, JsonValue], parsed.model_dump(mode="json"))


def parse_five_role_trace(artifact: object) -> FiveRoleTrace:
    return FiveRoleTrace.model_validate(artifact)


def load_five_role_trace_json(raw: str | bytes) -> FiveRoleTrace:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_five_role_trace(document)


def dump_five_role_trace(artifact: FiveRoleTrace) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_five_role_trace(artifact).model_dump(mode="json"))


def parse_source_tool_trace(artifact: object) -> SourceToolTrace:
    return SourceToolTrace.model_validate(artifact)


def load_source_tool_trace_json(raw: str | bytes) -> SourceToolTrace:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_source_tool_trace(document)


def dump_source_tool_trace(artifact: SourceToolTrace) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_source_tool_trace(artifact).model_dump(mode="json"))


def parse_model_benchmark_trace(artifact: object) -> ModelBenchmarkTrace:
    return ModelBenchmarkTrace.model_validate(artifact)


def load_model_benchmark_trace_json(raw: str | bytes) -> ModelBenchmarkTrace:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_model_benchmark_trace(document)


def dump_model_benchmark_trace(artifact: ModelBenchmarkTrace) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_model_benchmark_trace(artifact).model_dump(mode="json"))
