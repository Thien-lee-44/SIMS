"""Strict metadata-only readers/export; no archive or runtime authentication."""

import json
from typing import cast

from pydantic import JsonValue

from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.tracing.errors import TraceValidationError
from incident_platform.tracing.model import (
    TraceRecordV2,
    TraceRecordV3,
    TraceRecordV4,
    TraceRecordV5,
    TraceRecordV6,
)


def parse_trace_record_v2(artifact: object) -> TraceRecordV2:
    """Inspect original source attributes; never silently drop unregistered metadata."""
    return TraceRecordV2.model_validate(artifact)


def load_trace_record_v2_json(raw: str | bytes) -> TraceRecordV2:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_trace_record_v2(document)


def dump_trace_record_v2(artifact: TraceRecordV2) -> dict[str, JsonValue]:
    """Revalidate source, including unchecked copies/nested subclasses, before export."""
    parsed = parse_trace_record_v2(artifact)
    return cast(dict[str, JsonValue], parsed.model_dump(mode="json"))


def trace_record_v2_json_bytes(artifact: TraceRecordV2) -> bytes:
    return json.dumps(
        dump_trace_record_v2(artifact), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def parse_trace_record_v3(artifact: object) -> TraceRecordV3:
    return TraceRecordV3.model_validate(artifact)


def load_trace_record_v3_json(raw: str | bytes) -> TraceRecordV3:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_trace_record_v3(document)


def dump_trace_record_v3(artifact: TraceRecordV3) -> dict[str, JsonValue]:
    parsed = parse_trace_record_v3(artifact)
    return cast(dict[str, JsonValue], parsed.model_dump(mode="json"))


def parse_trace_record_v4(artifact: object) -> TraceRecordV4:
    return TraceRecordV4.model_validate(artifact)


def load_trace_record_v4_json(raw: str | bytes) -> TraceRecordV4:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_trace_record_v4(document)


def dump_trace_record_v4(artifact: TraceRecordV4) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_trace_record_v4(artifact).model_dump(mode="json"))


def parse_trace_record_v5(artifact: object) -> TraceRecordV5:
    return TraceRecordV5.model_validate(artifact)


def load_trace_record_v5_json(raw: str | bytes) -> TraceRecordV5:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_trace_record_v5(document)


def dump_trace_record_v5(artifact: TraceRecordV5) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_trace_record_v5(artifact).model_dump(mode="json"))


def parse_trace_record_v6(artifact: object) -> TraceRecordV6:
    return TraceRecordV6.model_validate(artifact)


def load_trace_record_v6_json(raw: str | bytes) -> TraceRecordV6:
    try:
        document = strict_json_loads(raw)
    except InvalidJsonError as exc:
        raise TraceValidationError(exc.code) from None
    return parse_trace_record_v6(document)


def dump_trace_record_v6(artifact: TraceRecordV6) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], parse_trace_record_v6(artifact).model_dump(mode="json"))
