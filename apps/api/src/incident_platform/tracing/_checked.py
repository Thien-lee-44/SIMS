"""Source-preserving in-process trace boundary; no input is echoed on rejection."""

from pydantic import BaseModel, ValidationError

from incident_platform.contracts.source_snapshot import SourceSnapshotError
from incident_platform.contracts.strict_json import find_json_value_problem
from incident_platform.tracing._source import trace_source
from incident_platform.tracing.errors import TraceValidationError, pydantic_rejection


def checked_model[M: BaseModel](model: type[M], value: object) -> M:
    try:
        document = trace_source(value)
    except SourceSnapshotError as exc:
        raise TraceValidationError("TRACE_RESULT_MISMATCH", exc.violations[0].loc) from None
    if find_json_value_problem(document) is not None:
        raise TraceValidationError("INVALID_JSON")
    try:
        return model.model_validate(document)
    except ValidationError as exc:
        raise pydantic_rejection(exc) from None
