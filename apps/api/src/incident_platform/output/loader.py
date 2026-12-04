"""Read and write incident replies."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.reply_check_codes import MISSING_REPLY_OUTCOME
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.model import OutputKind, StructuredOutput


class StructuredOutputValidationError(ArtifactRejectedError):
    """Structured rejection of an output document or of an unvalidated model copy."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} structured-output violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": OutputKind.REPORT,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_structured_output(artifact: object) -> StructuredOutput:
    """Check the report fields and return any violations without changing the input."""
    if not isinstance(artifact, Mapping):
        raise StructuredOutputValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    try:
        return StructuredOutput.model_validate(artifact)
    except ValidationError as exc:
        violations = _named_violations(
            violations_from_pydantic(exc), outcome_absent=artifact.get("outcome") is None
        )
        raise StructuredOutputValidationError(tuple(violations)) from exc


def load_structured_output_json(raw: str | bytes) -> StructuredOutput:
    """Read model text as JSON and check its reply fields."""
    return parse_structured_output(strict_json_loads(raw))


def dump_structured_output(output: StructuredOutput) -> dict[str, JsonValue]:
    """Revalidate before export, so a `model_construct`/`model_copy` result cannot
    bypass validation."""
    try:
        validated = StructuredOutput.model_validate(output)
    except ValidationError as exc:
        raise StructuredOutputValidationError(tuple(violations_from_pydantic(exc))) from exc
    return cast(dict[str, JsonValue], validated.model_dump(mode="json"))


def _named_violations(
    violations: list[ContractViolation], *, outcome_absent: bool
) -> list[ContractViolation]:
    """Report a specific code for each output rule listed below."""
    named: list[ContractViolation] = []
    for violation in violations:
        if violation.loc == ("outcome",) and outcome_absent:
            named.append(
                ContractViolation(
                    MISSING_REPLY_OUTCOME,
                    violation.loc,
                    "a structured output requires a reply outcome",
                )
            )
        elif violation.loc == ("recommended_decision",) and violation.code == "literal_error":
            named.append(
                ContractViolation(
                    "UNKNOWN_DECISION_VALUE",
                    violation.loc,
                    "the recommended decision is not in the closed vocabulary",
                )
            )
        elif violation.loc == ("outcome", "status") and violation.code == "literal_error":
            named.append(
                ContractViolation(
                    "UNKNOWN_REPLY_STATUS",
                    violation.loc,
                    "the reply status is not in the closed vocabulary",
                )
            )
        else:
            named.append(violation)
    return named
