"""Exact-version reader and exporter for `structured_output` artifacts (PLAN-04 §2.3)."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.output.model import (
    STRUCTURED_OUTPUT_SCHEMA_ID,
    SUPPORTED_STRUCTURED_OUTPUT_SCHEMA_VERSIONS,
    StructuredOutput,
)


class StructuredOutputValidationError(ArtifactRejectedError):
    """Structured rejection of an output document or of an unvalidated model copy."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} structured-output violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": STRUCTURED_OUTPUT_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_structured_output(artifact: object) -> StructuredOutput:
    """Validate one document of an exact registered version.

    Raises `EnvelopeError` for the envelope and `StructuredOutputValidationError` for
    the content; the document is never repaired.
    """
    if not isinstance(artifact, Mapping):
        raise StructuredOutputValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object"),)
        )
    check_envelope(
        artifact, STRUCTURED_OUTPUT_SCHEMA_ID, SUPPORTED_STRUCTURED_OUTPUT_SCHEMA_VERSIONS
    )
    try:
        return StructuredOutput.model_validate(artifact)
    except ValidationError as exc:
        violations = _named_violations(
            violations_from_pydantic(exc), terminal_absent=artifact.get("terminal") is None
        )
        raise StructuredOutputValidationError(tuple(violations)) from exc


def load_structured_output_json(raw: str | bytes) -> StructuredOutput:
    """Decode untrusted model text with the strict decoder, then validate it."""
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
    violations: list[ContractViolation], *, terminal_absent: bool
) -> list[ContractViolation]:
    """Give the #75 acceptance cases their own codes instead of generic Pydantic types."""
    named: list[ContractViolation] = []
    for violation in violations:
        if violation.loc == ("terminal",) and terminal_absent:
            named.append(
                ContractViolation(
                    "MISSING_TERMINAL_OUTCOME",
                    violation.loc,
                    "a structured output requires a terminal outcome",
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
        elif violation.loc == ("terminal", "status") and violation.code == "literal_error":
            named.append(
                ContractViolation(
                    "UNKNOWN_TERMINAL_STATUS",
                    violation.loc,
                    "the terminal status is not in the closed vocabulary",
                )
            )
        else:
            named.append(violation)
    return named
