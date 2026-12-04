"""Read, write and hash saved procedure results.

The caller checks source access and the saved state before using this result.
"""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import JsonEncodingError, write_stable_json
from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    SOP_EVALUATION_HASH_FIELDS_ID,
)
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    JSON_ENCODING_FAILED,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.sop.evaluation_model import (
    SOP_EVALUATION_SCHEMA_ID,
    SopEvaluation,
)
from incident_platform.sop.evaluation_sources import ArtifactHash


class SopEvaluationValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} SOP evaluation inspection violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": SOP_EVALUATION_SCHEMA_ID,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_sop_evaluation(artifact: object) -> SopEvaluation:
    """Check the saved result fields and how they agree with each other."""
    try:
        document = copy_source_values(artifact)
    except SourceCopyError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    if not isinstance(document, Mapping):
        raise SopEvaluationValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a SOP evaluation object"),)
        )
    problem = find_json_value_problem(document)
    if problem is not None:
        raise SopEvaluationValidationError((ContractViolation(INVALID_JSON_VALUE, (), problem),))
    try:
        return SopEvaluation.model_validate(document)
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_sop_evaluation_json(raw: str | bytes) -> SopEvaluation:
    return parse_sop_evaluation(strict_json_loads(raw))


def dump_sop_evaluation(evaluation: SopEvaluation) -> dict[str, JsonValue]:
    """Check the fields again before saving the result."""
    if not isinstance(evaluation, SopEvaluation):
        raise TypeError("dump_sop_evaluation needs a SopEvaluation")
    return cast(
        dict[str, JsonValue],
        parse_sop_evaluation(evaluation).model_dump(mode="json", exclude_unset=True),
    )


def sop_evaluation_json_bytes(evaluation: SopEvaluation) -> bytes:
    document = dump_sop_evaluation(evaluation)
    try:
        return write_stable_json(_normalize_evaluation(document))
    except JsonEncodingError as exc:
        raise SopEvaluationValidationError(
            (ContractViolation(JSON_ENCODING_FAILED, (), "Could not write the SOP result as stable JSON."),)
        ) from exc


def hash_sop_evaluation(evaluation: SopEvaluation) -> ArtifactHash:
    return ArtifactHash(
        value=hash_bytes(sop_evaluation_json_bytes(evaluation)),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=SOP_EVALUATION_HASH_FIELDS_ID,
    )


_SET_PATHS = frozenset(
    {
        *(
            ("input", name)
            for name in (
                "evidence_sources",
                "sop_sources",
                "map_refs",
                "dt_contexts",
                "operator_sources",
                "targets",
                "item_bindings",
            )
        ),
        ("requirement_results",),
        ("requirement_results", "*", "binding", "source_refs"),
        ("requirement_results", "*", "binding", "conflict_refs"),
        ("step_results",),
        ("step_results", "*", "authority_results"),
        ("step_results", "*", "mandatory_guard"),
        ("step_results", "*", "transition_results"),
        ("step_results", "*", "predicate_results", "*", "requirement_refs"),
        ("step_results", "*", "predicate_results", "*", "source_refs"),
        (
            "step_results",
            "*",
            "transition_results",
            "*",
            "predicate_results",
            "*",
            "requirement_refs",
        ),
        ("step_results", "*", "transition_results", "*", "predicate_results", "*", "source_refs"),
        ("missing_item_links",),
        ("missing_item_proposals",),
        ("missing_item_proposals", "*", "candidate_source_or_tool_ids"),
    }
)


def _normalize_evaluation(value: JsonValue, path: tuple[str, ...] = ()) -> JsonValue:
    if isinstance(value, dict):
        return {key: _normalize_evaluation(child, path + (key,)) for key, child in value.items()}
    if isinstance(value, list):
        values = [_normalize_evaluation(child, path + ("*",)) for child in value]
        if path in _SET_PATHS:
            values.sort(key=write_stable_json)
        return values
    return value
