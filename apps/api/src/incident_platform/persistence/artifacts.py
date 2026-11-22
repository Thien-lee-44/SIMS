"""Exact-reader inspection retention, explicitly not canonical evaluation history."""

from collections.abc import Callable, Mapping

from pydantic import BaseModel

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import parse_dt_context
from incident_platform.digital_twin.loader import parse_dt_snapshot
from incident_platform.evidence.loader import parse_evidence
from incident_platform.experiments.paired_records import (
    parse_experiment_config_v3,
    parse_run_record_v3,
)
from incident_platform.experiments.pilot_records import (
    parse_experiment_config_v2,
    parse_run_record_v2,
)
from incident_platform.experiments.records import (
    parse_experiment_config,
    parse_export_manifest,
    parse_run_record,
    parse_trace_record,
)
from incident_platform.output.full_io import parse_full_output
from incident_platform.output.loader import parse_structured_output
from incident_platform.persistence.errors import PersistenceError
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.loader import parse_sop_definition
from incident_platform.tracing.loader import parse_trace_record_v2, parse_trace_record_v3

_READERS: dict[tuple[str, str], Callable[[object], BaseModel]] = {
    ("evidence_record", "1.0.0"): parse_evidence,
    ("evidence_record", "2.0.0"): parse_evidence,
    ("sop_definition", "1.0.0"): parse_sop_definition,
    ("sop_evaluation", "1.0.0"): parse_sop_evaluation,
    ("dt_snapshot", "1.0.0"): parse_dt_snapshot,
    ("dt_context", "1.0.0"): parse_dt_context,
    ("experiment_config", "1.0.0"): parse_experiment_config,
    ("experiment_config", "2.0.0"): parse_experiment_config_v2,
    ("experiment_config", "3.0.0"): parse_experiment_config_v3,
    ("run_record", "1.0.0"): parse_run_record,
    ("run_record", "2.0.0"): parse_run_record_v2,
    ("run_record", "3.0.0"): parse_run_record_v3,
    ("trace_record", "1.0.0"): parse_trace_record,
    ("trace_record", "2.0.0"): parse_trace_record_v2,
    ("trace_record", "3.0.0"): parse_trace_record_v3,
    ("structured_output", "1.0.0"): parse_structured_output,
    ("structured_output", "2.0.0"): parse_full_output,
    ("export_manifest", "1.0.0"): parse_export_manifest,
}


def inspect_artifact(raw: bytes) -> BaseModel:
    if not isinstance(raw, bytes):
        raise TypeError("retention requires original JSON bytes")
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise PersistenceError(
            "INVALID_RETAINED_ARTIFACT", "retained artifact must be an exact registered object"
        )
    identity = (document.get("schema_id"), document.get("schema_version"))
    if not all(isinstance(value, str) for value in identity):
        raise PersistenceError(
            "INVALID_RETAINED_ARTIFACT", "retained artifact needs its exact schema envelope"
        )
    reader = _READERS.get((str(identity[0]), str(identity[1])))
    if reader is None:
        raise PersistenceError(
            "UNSUPPORTED_RETAINED_ARTIFACT", "no exact retained-artifact reader is registered"
        )
    return reader(document)
