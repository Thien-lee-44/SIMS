"""Check the first saved output format against the run and its delivered evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from incident_platform.common.validation import build_rule_pipeline
from incident_platform.contracts.errors import (
    INCIDENT_ID_MISMATCH,
    RUN_ID_MISMATCH,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.reply_check_codes import (
    REPLY_TOO_LARGE,
    UNDELIVERED_EVIDENCE_REFERENCE,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.output.loader import (
    StructuredOutputValidationError,
    parse_structured_output,
)
from incident_platform.output.model import StructuredOutput
from incident_platform.output.validation_rules import raw_output_exceeds_limit

INVALID_OUTPUT_FAILURE_CLASS: Literal["invalid_output"] = "invalid_output"
# The runner records which rules checked the reply.
BASIC_OUTPUT_CHECK_ID = "check_basic_output"
REPORT_REPLY_FIELDS = "report_reply_fields"
OutputCandidate = str | bytes | Mapping[str, object] | StructuredOutput


class OutputContext(BaseModel):
    """What the runner knows about the execution, independent of the model's output."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    incident_id: StableId
    # None when the configuration has no IncidentState input.
    state_version: StateVersion | None
    # Require a set so a string cannot become a set of individual characters.
    delivered_evidence_ids: Annotated[frozenset[StableId], Field(strict=True)]
    # Check the text length before reading JSON. Leave the limit empty only when
    # the caller already checks it, as the B1 model request does.
    max_raw_output_chars: Annotated[int, Field(strict=True, ge=1)] | None


class InvalidOutputContextError(ArtifactRejectedError):
    """The run details are invalid, so the reply check cannot start."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} output-context violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [violation.to_dict() for violation in self.violations]}


@dataclass(frozen=True, slots=True)
class OutputValidationResult:
    """Kept for valid and invalid attempts alike. `output` is set only when valid, so
    an output that failed validation cannot be used downstream (NF3)."""

    violations: tuple[ContractViolation, ...]
    output: StructuredOutput | None

    def __post_init__(self) -> None:
        if (self.output is None) != bool(self.violations):
            raise ValueError("a result has an output exactly when it has no violations")

    @property
    def is_valid(self) -> bool:
        return not self.violations

    @property
    def failure_class(self) -> Literal["invalid_output"] | None:
        return None if self.is_valid else INVALID_OUTPUT_FAILURE_CLASS


def validate_structured_output(
    candidate: OutputCandidate, context: OutputContext
) -> OutputValidationResult:
    """Validate raw model text or a decoded document; report, never repair.

    Every rejection of the candidate, including undecodable text, is a result with
    `invalid_output`. Only an invalid `context` (a caller error) raises.
    """
    trusted = _revalidated_context(context)
    limit = trusted.max_raw_output_chars
    if raw_output_exceeds_limit(candidate, limit):
        return _invalid(
            (
                ContractViolation(
                    REPLY_TOO_LARGE, (), f"The raw reply exceeds the {limit} character limit."
                ),
            )
        )
    try:
        output = _parse(candidate)
    except InvalidJsonError as exc:
        return _invalid((ContractViolation(exc.code, (), exc.message),))
    except StructuredOutputValidationError as exc:
        return _invalid(exc.violations)
    violations = _check_basic_output(output, trusted)
    if violations:
        return _invalid(violations)
    return OutputValidationResult(violations=(), output=output)


def _parse(candidate: object) -> StructuredOutput:
    if isinstance(candidate, (str, bytes)):
        return parse_structured_output(strict_json_loads(candidate))
    if isinstance(candidate, StructuredOutput):
        # Revalidates `model_construct`/`model_copy` results, which skip validation.
        try:
            return StructuredOutput.model_validate(candidate)
        except ValidationError as exc:
            raise StructuredOutputValidationError(tuple(violations_from_pydantic(exc))) from exc
    return parse_structured_output(candidate)


def _revalidated_context(context: OutputContext) -> OutputContext:
    try:
        return OutputContext.model_validate(context)
    except ValidationError as exc:
        raise InvalidOutputContextError(tuple(violations_from_pydantic(exc))) from exc


def _check_run_details(
    output: StructuredOutput, context: OutputContext
) -> tuple[ContractViolation, ...]:
    violations: list[ContractViolation] = []
    if output.run_id != context.run_id:
        violations.append(
            ContractViolation(RUN_ID_MISMATCH, ("run_id",), "run_id is not the executing run")
        )
    if output.incident_id != context.incident_id:
        violations.append(
            ContractViolation(
                INCIDENT_ID_MISMATCH, ("incident_id",), "incident_id is not the run's incident"
            )
        )
    if output.state_version != context.state_version:
        expected = "null" if context.state_version is None else str(context.state_version)
        violations.append(
            ContractViolation(
                "STATE_VERSION_MISMATCH",
                ("state_version",),
                f"state_version must be {expected} for this run",
            )
        )
    return tuple(violations)


def _check_delivered_evidence(
    output: StructuredOutput, context: OutputContext
) -> tuple[ContractViolation, ...]:
    return tuple(
        ContractViolation(
            UNDELIVERED_EVIDENCE_REFERENCE,
            (*loc, "evidence_id"),
            f"evidence {citation.evidence_id!r} was not delivered to this run",
        )
        for loc, citation in output.cited_evidence()
        if citation.evidence_id not in context.delivered_evidence_ids
    )


def _invalid(violations: tuple[ContractViolation, ...]) -> OutputValidationResult:
    return OutputValidationResult(violations=violations, output=None)



_check_basic_output = build_rule_pipeline(
    _check_run_details, _check_delivered_evidence, stop_on_error=False
)
