"""Exact v2 readers and references; parsing never establishes source ownership."""

from collections.abc import Mapping
from typing import overload

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.raw_evidence import RawRecord, RawSourceError, raw_record_digest
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.sop.location_models import (
    EvaluationRefV2,
    RawEvaluationRefV2,
    RawSopEvaluationV2,
    SopEvaluationV2,
)


def load_raw_evaluation_v2(raw: str | bytes) -> RawSopEvaluationV2:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError("NOT_AN_OBJECT", "artifact must be a JSON object")
    check_envelope(document, "raw_sop_evaluation", frozenset({"2.0.0"}))
    return RawSopEvaluationV2.model_validate(document)


def load_state_evaluation_v2(raw: str | bytes) -> SopEvaluationV2:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError("NOT_AN_OBJECT", "artifact must be a JSON object")
    check_envelope(document, "sop_evaluation", frozenset({"2.0.0"}))
    return SopEvaluationV2.model_validate(document)


@overload
def evaluation_reference_v2(evaluation: RawSopEvaluationV2) -> RawEvaluationRefV2: ...
@overload
def evaluation_reference_v2(evaluation: SopEvaluationV2) -> EvaluationRefV2: ...


def evaluation_reference_v2(
    evaluation: RawSopEvaluationV2 | SopEvaluationV2,
) -> RawEvaluationRefV2 | EvaluationRefV2:
    checked: RawRecord
    if isinstance(evaluation, RawSopEvaluationV2):
        checked = RawSopEvaluationV2.model_validate(evaluation)
        return RawEvaluationRefV2(
            schema_id="raw_sop_evaluation",
            schema_version="2.0.0",
            evaluation_id=evaluation.evaluation_id,
            artifact_sha256=raw_record_digest(checked),
            hash_algorithm="sha-256",
            canonicalization_id="plan04-jcs-rfc8785-v1",
            projection_id="raw-sop-evaluation-document-r2",
        )
    checked = SopEvaluationV2.model_validate(evaluation)
    return EvaluationRefV2(
        schema_id="sop_evaluation",
        schema_version="2.0.0",
        evaluation_id=evaluation.evaluation_id,
        artifact_sha256=raw_record_digest(checked),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="sop-evaluation-document-r2",
    )
