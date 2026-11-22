"""Exact evaluation inspection reader/writer and complete-document artifact identity.

These functions never authenticate source truth, authority or retained-state claims.
"""

from collections.abc import Mapping
from hashlib import sha256
from typing import cast

import rfc8785
from pydantic import JsonValue, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import find_json_value_problem, strict_json_loads
from incident_platform.sop.evaluation_model import (
    SOP_EVALUATION_SCHEMA_ID,
    SUPPORTED_SOP_EVALUATION_VERSIONS,
    SopEvaluation,
)
from incident_platform.sop.evaluation_sources import ArtifactHash

SOP_EVALUATION_PROJECTION_ID = "sop-evaluation-document-r1"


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
    """Validate inspection shape/internal consistency, never external source truth."""
    if isinstance(artifact, Mapping):
        check_envelope(artifact, SOP_EVALUATION_SCHEMA_ID, SUPPORTED_SOP_EVALUATION_VERSIONS)
    try:
        document = source_snapshot(artifact)
    except SourceSnapshotError as exc:
        raise SopEvaluationValidationError(exc.violations) from exc
    if not isinstance(document, Mapping):
        raise SopEvaluationValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a SOP evaluation object"),)
        )
    check_envelope(document, SOP_EVALUATION_SCHEMA_ID, SUPPORTED_SOP_EVALUATION_VERSIONS)
    problem = find_json_value_problem(document)
    if problem is not None:
        raise SopEvaluationValidationError((ContractViolation("INVALID_JSON_VALUE", (), problem),))
    try:
        return SopEvaluation.model_validate(document)
    except ValidationError as exc:
        raise SopEvaluationValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_sop_evaluation_json(raw: str | bytes) -> SopEvaluation:
    return parse_sop_evaluation(strict_json_loads(raw))


def dump_sop_evaluation(evaluation: SopEvaluation) -> dict[str, JsonValue]:
    """Revalidate original attributes before serializing an inspection document."""
    if not isinstance(evaluation, SopEvaluation):
        raise TypeError("dump_sop_evaluation needs a SopEvaluation")
    return cast(
        dict[str, JsonValue],
        parse_sop_evaluation(evaluation).model_dump(mode="json", exclude_unset=True),
    )


def canonical_sop_evaluation_bytes(evaluation: SopEvaluation) -> bytes:
    document = dump_sop_evaluation(evaluation)
    try:
        return rfc8785.dumps(_normalize_evaluation(document))
    except rfc8785.CanonicalizationError as exc:
        raise SopEvaluationValidationError(
            (ContractViolation("CANONICALIZATION_FAILED", (), "cannot canonicalize evaluation"),)
        ) from exc


def hash_sop_evaluation(evaluation: SopEvaluation) -> ArtifactHash:
    return ArtifactHash(
        value=sha256(canonical_sop_evaluation_bytes(evaluation)).hexdigest(),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id=SOP_EVALUATION_PROJECTION_ID,
    )


_SET_PATHS = frozenset(
    {
        *(
            ("input", name)
            for name in (
                "evidence_sources",
                "sop_sources",
                "dt_snapshots",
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
            values.sort(key=rfc8785.dumps)
        return values
    return value
