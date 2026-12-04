"""Open saved files with the parser for their recorded format."""

from collections.abc import Callable, Mapping

from pydantic import BaseModel

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import parse_dt_context
from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.evidence.loader import parse_evidence
from incident_platform.evidence.model import EvidenceKind
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_RECORD_KIND,
    EVIDENCE_RUN_SETTINGS_KIND,
    parse_evidence_run_record,
    parse_evidence_run_settings,
)
from incident_platform.experiments.storage.paired_records import (
    RAW_AND_STATE_RUN_RECORD_KIND,
    RAW_AND_STATE_RUN_SETTINGS_KIND,
    parse_raw_and_state_record,
    parse_raw_and_state_settings,
)
from incident_platform.experiments.storage.run_records import (
    ACTION_TRACE_KIND,
    EVIDENCE_RUN_MANIFEST_KIND,
    parse_evidence_run_manifest,
    parse_trace_record,
)
from incident_platform.output.full_io import parse_full_output
from incident_platform.output.loader import parse_structured_output
from incident_platform.output.model import OutputKind
from incident_platform.persistence.errors import PersistenceError
from incident_platform.sop.definition_io import parse_sop_definition
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.tracing.loader import parse_basic_run_trace, parse_raw_and_state_trace
from incident_platform.tracing.model import BASIC_RUN_TRACE_KIND, RAW_AND_STATE_TRACE_KIND

_READERS: dict[str, Callable[[object], BaseModel]] = {
    EvidenceKind.RECORD: parse_evidence,
    EvidenceKind.WITH_SOURCE: parse_evidence,
    "sop_definition": parse_sop_definition,
    "sop_evaluation": parse_sop_evaluation,
    "building_map": parse_dt_map,
    "dt_context": parse_dt_context,
    EVIDENCE_RUN_SETTINGS_KIND: parse_evidence_run_settings,
    RAW_AND_STATE_RUN_SETTINGS_KIND: parse_raw_and_state_settings,
    EVIDENCE_RUN_RECORD_KIND: parse_evidence_run_record,
    RAW_AND_STATE_RUN_RECORD_KIND: parse_raw_and_state_record,
    ACTION_TRACE_KIND: parse_trace_record,
    BASIC_RUN_TRACE_KIND: parse_basic_run_trace,
    RAW_AND_STATE_TRACE_KIND: parse_raw_and_state_trace,
    OutputKind.REPORT: parse_structured_output,
    OutputKind.STATE: parse_full_output,
    EVIDENCE_RUN_MANIFEST_KIND: parse_evidence_run_manifest,
}


def inspect_artifact(raw: bytes) -> BaseModel:
    if not isinstance(raw, bytes):
        raise TypeError("Save the original JSON bytes.")
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise PersistenceError(
            "INVALID_SAVED_ARTIFACT", "A saved record must be a JSON object."
        )
    reader = _READERS.get(saved_record_kind(document.get("schema_id")))
    if reader is None:
        raise PersistenceError(
            "UNSUPPORTED_SAVED_ARTIFACT", "There is no reader for this saved record format."
        )
    return reader(document)


def saved_record_kind(value: object) -> str:
    if not isinstance(value, str):
        raise PersistenceError("INVALID_SAVED_ARTIFACT", "A saved record needs a named kind.")
    return value
