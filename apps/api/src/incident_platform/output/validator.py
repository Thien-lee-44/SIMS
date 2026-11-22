"""Deterministic structural validation at the shared B1–B4 output boundary (OUT-01).

The validator checks the document against the trusted execution context, never
against identities the model wrote about itself. SOP/DT resolution, applicability,
authority, loop bounds and semantic support are VAL-01/VAL-02 work (ADR 0007 §2–§3).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.output.loader import (
    StructuredOutputValidationError,
    parse_structured_output,
)
from incident_platform.output.model import StructuredOutput

INVALID_OUTPUT_FAILURE_CLASS: Literal["invalid_output"] = "invalid_output"
# Identity of the validation rules (experiment contract §2: "validator/terminal-rule
# versions"). A new revision is needed whenever a rule changes, even for the same schema.
STRUCTURED_OUTPUT_VALIDATOR_VERSION = "structured-output-validator-r1"
OutputCandidate = str | bytes | Mapping[str, object] | StructuredOutput


class OutputContext(BaseModel):
    """What the runner knows about the execution, independent of the model's output."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    run_id: StableId
    incident_id: StableId
    # None when the configuration has no IncidentState input (B1, contract §3.1).
    state_version: StateVersion | None
    # Strict: a str would otherwise be read as a set of its characters (review of #84).
    delivered_evidence_ids: Annotated[frozenset[StableId], Field(strict=True)]
    # Admission bound on raw text (characters of a str, bytes of a bytes candidate),
    # checked before strict JSON decoding. None only when the caller already bounds the
    # text, as the inference port's max_output_chars does on the B1 path (review of #88).
    max_raw_output_chars: Annotated[int, Field(strict=True, ge=1)] | None


class InvalidOutputContextError(ArtifactRejectedError):
    """The caller's execution context is invalid; no output was judged."""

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
    too_large = _oversized(candidate, trusted.max_raw_output_chars)
    if too_large is not None:
        return _invalid((too_large,))
    try:
        output = _parse(candidate)
    except InvalidJsonError as exc:
        return _invalid((ContractViolation(exc.code, (), exc.message),))
    except EnvelopeError as exc:
        field = "schema_id" if exc.code is EnvelopeErrorCode.UNKNOWN_SCHEMA_ID else "schema_version"
        message = "the structured-output envelope is invalid"
        return _invalid((ContractViolation(exc.code.value, (field,), message),))
    except StructuredOutputValidationError as exc:
        return _invalid(exc.violations)
    violations = (*_binding_violations(output, trusted), *_undelivered(output, trusted))
    if violations:
        return _invalid(violations)
    return OutputValidationResult(violations=(), output=output)


def _oversized(candidate: object, limit: int | None) -> ContractViolation | None:
    if limit is None or not isinstance(candidate, (str, bytes)) or len(candidate) <= limit:
        return None
    return ContractViolation(
        "OUTPUT_TOO_LARGE", (), f"raw output exceeds the admission bound of {limit}"
    )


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


def _binding_violations(
    output: StructuredOutput, context: OutputContext
) -> tuple[ContractViolation, ...]:
    violations: list[ContractViolation] = []
    if output.run_id != context.run_id:
        violations.append(
            ContractViolation("RUN_ID_MISMATCH", ("run_id",), "run_id is not the executing run")
        )
    if output.incident_id != context.incident_id:
        violations.append(
            ContractViolation(
                "INCIDENT_ID_MISMATCH", ("incident_id",), "incident_id is not the run's incident"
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


def _undelivered(output: StructuredOutput, context: OutputContext) -> tuple[ContractViolation, ...]:
    return tuple(
        ContractViolation(
            "UNDELIVERED_EVIDENCE_REFERENCE",
            (*loc, "evidence_id"),
            f"evidence {citation.evidence_id!r} was not delivered to this run",
        )
        for loc, citation in output.cited_evidence()
        if citation.evidence_id not in context.delivered_evidence_ids
    )


def _invalid(violations: tuple[ContractViolation, ...]) -> OutputValidationResult:
    return OutputValidationResult(violations=violations, output=None)
