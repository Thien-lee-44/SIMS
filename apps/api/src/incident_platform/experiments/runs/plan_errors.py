"""Turn plan validation errors into a safe error code and field path."""

from pydantic import JsonValue

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.reply_check_codes import (
    MISSING_HANDOFF_DECISION_REQUEST,
    UNEXPECTED_HANDOFF_DECISION_REQUEST,
)
from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY, InvalidJsonError
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.reference_output import RAW_EVIDENCE_SCOPE_BASIS
from incident_platform.sop.raw_evaluation import SopCheckKind

_REASONS = frozenset({
    "json_syntax", "json_duplicate_key", "json_constraint", "schema_discriminator",
    "schema_missing_field", "schema_extra_field", "schema_wrong_type", "schema_constraint",
    "raw_has_state_item_ids", "run_mismatch", "incident_mismatch",
    "basis_kind_mismatch", "basis_identity_mismatch",
    "role_identity_mismatch", "role_proposal_limit", "role_proposal_permission", "role_state_delta_rejected",
    "handoff_decision_missing", "handoff_decision_unexpected",
    "string_pattern_mismatch",
})
_PATH_COMPONENTS = frozenset({
    "schema_id", "run_id", "incident_id", "basis", "kind", "scope", "state",
    "state_version", "state_hash", "assessment", "claims", "proposed_actions", "recommended_decision",
    "outcome", "unresolved_conflicts", "mandatory_missing_information", "source_findings",
    "evidence_refs", "sop_refs", "digital_twin_refs", "evaluation", "context", "claim_id",
    "step_id", "finding", "requirement_id", "<field>", "<index>",
})
_OUTCOME_FIELDS = frozenset({"status", "reason", "operator_decision_requested"})
_NAMED_ROLE_CHILDREN = frozenset({
    "role_id", "role_profile", "reason", "proposals", "output", "claim_checks",
})
_EVALUATION_BRANCHES = frozenset({SopCheckKind.EVIDENCE_LOCATION, SopCheckKind.STATE_LOCATION})
_EVALUATION_PATTERN_FIELDS = frozenset({"artifact_sha256", "evaluation_id"})
_SCHEMA_TYPES = frozenset({
    "string_type", "int_type", "float_type", "bool_type", "list_type",
    "tuple_type", "dict_type", "model_type", NOT_AN_OBJECT,
})


def _source_finding_evaluation_path(path: tuple[str | int, ...]) -> bool:
    return (
        len(path) >= 4 and path[0] == "source_findings"
        and (type(path[1]) is int or path[1] == "<index>")
        and path[2] == "evaluation" and path[3] in _EVALUATION_BRANCHES
    )


_RAW_EVIDENCE_ENTRY_FIELDS = frozenset({"schema_id", "evidence_id", "record_sha256"})


def _raw_basis_evidence_path(path: tuple[str | int, ...]) -> bool:
    return (len(path) in (5, 6) and path[:4] == ("basis", RAW_EVIDENCE_SCOPE_BASIS, "scope", "evidence")
            and (type(path[4]) is int or path[4] == "<index>"))


def planning_rejection(reason: str, path: tuple[str | int, ...] = ()) -> dict[str, JsonValue]:
    """Keep only error codes and field paths that are safe to show."""
    evaluation_path = _source_finding_evaluation_path(path)
    raw_path = _raw_basis_evidence_path(path)
    raw_leaf = raw_path and len(path) == 6 and path[5] in _RAW_EVIDENCE_ENTRY_FIELDS
    pattern_leaf = (evaluation_path and len(path) == 5 and path[4] in _EVALUATION_PATTERN_FIELDS
                    or raw_leaf and path[5] == "record_sha256")
    if reason == "string_pattern_mismatch" and not pattern_leaf:
        reason = "schema_constraint"
    components: list[JsonValue] = [
        "<index>" if type(part) is int else part if (
            part in _PATH_COMPONENTS
            or index == 1 and path[0] == "outcome" and part in _OUTCOME_FIELDS
            or index == 0 and part == "role_response"
            or index == 1 and path[0] == "role_response" and part in _NAMED_ROLE_CHILDREN
            or index == 3 and evaluation_path
            or index == 4 and evaluation_path and pattern_leaf
            or raw_path and index in (1, 3)
            or raw_leaf and index == 5
        ) else "<field>"
        for index, part in enumerate(path[:8])
    ]
    return {"reason": reason if reason in _REASONS else "schema_constraint", "path": components}


def planning_parse_rejection(
    error: Exception, *, named_role_response: bool = False,
) -> dict[str, JsonValue]:
    prefix = ("role_response",) if named_role_response else ()

    def describe_error(reason: str, path: tuple[str | int, ...] = ()) -> dict[str, JsonValue]:
        return planning_rejection(reason, prefix + path)

    if isinstance(error, InvalidJsonError):
        reason = {"INVALID_JSON": "json_syntax", DUPLICATE_JSON_KEY: "json_duplicate_key"}.get(
            error.code, "json_constraint",
        )
        return describe_error(reason)
    if isinstance(error, EnvelopeError):
        return describe_error("schema_discriminator", ("schema_id",))
    if isinstance(error, StructuredOutputValidationError) and error.violations:
        first = error.violations[0]
        if first.code == "value_error" and first.message == (
            "Value error, raw observations cannot impersonate incident state item IDs"
        ):
            return describe_error("raw_has_state_item_ids", first.loc)
        reason = {
            "union_tag_invalid": "schema_discriminator", "union_tag_not_found": "schema_discriminator",
            "literal_error": "schema_discriminator", "missing": "schema_missing_field",
            "extra_forbidden": "schema_extra_field",
            "string_pattern_mismatch": "string_pattern_mismatch",
            MISSING_HANDOFF_DECISION_REQUEST: "handoff_decision_missing",
            UNEXPECTED_HANDOFF_DECISION_REQUEST: "handoff_decision_unexpected",
        }.get(first.code, "schema_wrong_type" if first.code in _SCHEMA_TYPES else "schema_constraint")
        return describe_error(reason, first.loc)
    return describe_error("schema_constraint")


def read_saved_plan_error(value: object) -> dict[str, JsonValue] | None:
    """Check the saved error details before showing them."""
    if not isinstance(value, dict):
        return None
    reason, path = value.get("reason"), value.get("path")
    if isinstance(path, str):
        path = path.split(".") if path else []
    if not isinstance(reason, str) or reason not in _REASONS or not isinstance(path, list):
        return None
    if len(path) > 8 or any(not isinstance(part, str) for part in path):
        return None
    checked = planning_rejection(reason, tuple(path))
    return checked if checked["path"] == path and checked["reason"] == reason else None


def stored_planning_rejection(value: object) -> dict[str, JsonValue] | None:
    """Store the path as a single value because FullRecord copies lists as tuples."""
    checked = read_saved_plan_error(value)
    if checked is None:
        return None
    path = checked["path"]
    assert isinstance(path, list)
    return {"reason": checked["reason"], "path": ".".join(part for part in path if isinstance(part, str))}
