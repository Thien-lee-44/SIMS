"""Read, check, and verify structured incident output."""

from incident_platform.output.loader import (
    StructuredOutputValidationError,
    dump_structured_output,
    load_structured_output_json,
    parse_structured_output,
)
from incident_platform.output.model import (
    AssessmentClaim,
    DigitalTwinReference,
    EvidenceCitation,
    IncidentAssessment,
    MandatoryMissingInformation,
    ProposedAction,
    RecommendedDecision,
    ReplyOutcome,
    ReplyStatus,
    SopStepReference,
    StructuredOutput,
    UnresolvedConflict,
)
from incident_platform.output.validator import (
    InvalidOutputContextError,
    OutputCandidate,
    OutputContext,
    OutputValidationResult,
    validate_structured_output,
)

__all__ = [
    "AssessmentClaim",
    "DigitalTwinReference",
    "EvidenceCitation",
    "IncidentAssessment",
    "InvalidOutputContextError",
    "MandatoryMissingInformation",
    "OutputCandidate",
    "OutputContext",
    "OutputValidationResult",
    "ProposedAction",
    "RecommendedDecision",
    "SopStepReference",
    "StructuredOutput",
    "StructuredOutputValidationError",
    "ReplyOutcome",
    "ReplyStatus",
    "UnresolvedConflict",
    "dump_structured_output",
    "load_structured_output_json",
    "parse_structured_output",
    "validate_structured_output",
]

# Each reader checks the exact format its callers and saved records use.
from incident_platform.output.acceptance import (
    AcceptanceRecorder,
    AcceptanceResult,
    assess_full_output,
)
from incident_platform.output.full_io import (
    dump_full_output,
    load_full_output_json,
    parse_full_output,
)
from incident_platform.output.full_model import (
    FullStructuredOutput,
    RawEvidenceOutputBasis,
    StateOutputBasis,
)
from incident_platform.output.full_validator import (
    FullOutputContext,
    FullOutputValidationResult,
    InvalidFullOutputContextError,
    VerificationClaim,
    validate_full_output,
)
from incident_platform.output.policy import ExecutionCounts, OutputValidationPolicy
from incident_platform.output.verifier import (
    ClaimAssessor,
    ClaimCheck,
    ClaimVerificationResult,
    verify_claims,
)

__all__ += [
    "AcceptanceRecorder",
    "AcceptanceResult",
    "ClaimAssessor",
    "ClaimCheck",
    "ClaimVerificationResult",
    "ExecutionCounts",
    "FullOutputContext",
    "FullOutputValidationResult",
    "FullStructuredOutput",
    "InvalidFullOutputContextError",
    "OutputValidationPolicy",
    "RawEvidenceOutputBasis",
    "StateOutputBasis",
    "VerificationClaim",
    "assess_full_output",
    "dump_full_output",
    "load_full_output_json",
    "parse_full_output",
    "validate_full_output",
    "verify_claims",
]
