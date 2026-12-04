"""Read location check results and build their content references."""

from collections.abc import Mapping
from typing import overload

from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.raw_evidence import RawRecord, RawSourceError, raw_record_digest
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.sop.location_models import (
    RawCaseEvaluationRef,
    RawCaseSopEvaluation,
    StateCaseEvaluationRef,
    StateCaseSopEvaluation,
)
from incident_platform.sop.raw_evaluation import SopCheckHashFields, SopCheckKind


def load_raw_case_evaluation(raw: str | bytes) -> RawCaseSopEvaluation:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError(NOT_AN_OBJECT, "artifact must be a JSON object")
    return RawCaseSopEvaluation.model_validate(document)


def load_state_case_evaluation(raw: str | bytes) -> StateCaseSopEvaluation:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError(NOT_AN_OBJECT, "artifact must be a JSON object")
    return StateCaseSopEvaluation.model_validate(document)


@overload
def case_evaluation_reference(evaluation: RawCaseSopEvaluation) -> RawCaseEvaluationRef: ...
@overload
def case_evaluation_reference(evaluation: StateCaseSopEvaluation) -> StateCaseEvaluationRef: ...


def case_evaluation_reference(
    evaluation: RawCaseSopEvaluation | StateCaseSopEvaluation,
) -> RawCaseEvaluationRef | StateCaseEvaluationRef:
    checked: RawRecord
    if isinstance(evaluation, RawCaseSopEvaluation):
        checked = RawCaseSopEvaluation.model_validate(evaluation)
        return RawCaseEvaluationRef(
            schema_id=SopCheckKind.EVIDENCE_LOCATION,
            evaluation_id=evaluation.evaluation_id,
            artifact_sha256=raw_record_digest(checked),
            hash_algorithm=SHA256_ALGORITHM,
            json_format=JSON_FORMAT_RFC8785,
            hash_fields=SopCheckHashFields.DOCUMENT,
        )
    checked = StateCaseSopEvaluation.model_validate(evaluation)
    return StateCaseEvaluationRef(
        schema_id=SopCheckKind.STATE_LOCATION,
        evaluation_id=evaluation.evaluation_id,
        artifact_sha256=raw_record_digest(checked),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=SopCheckHashFields.DOCUMENT,
    )
