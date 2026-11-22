"""Shared B1–B4 structured output contract and structural validator (OUT-01)."""

from incident_platform.output.loader import (
    StructuredOutputValidationError,
    dump_structured_output,
    load_structured_output_json,
    parse_structured_output,
)
from incident_platform.output.model import (
    DECISION_TERMINAL_STATUS,
    STRUCTURED_OUTPUT_SCHEMA_ID,
    STRUCTURED_OUTPUT_SCHEMA_VERSION,
    SUPPORTED_STRUCTURED_OUTPUT_SCHEMA_VERSIONS,
    AssessmentClaim,
    DigitalTwinReference,
    EvidenceCitation,
    IncidentAssessment,
    MandatoryMissingInformation,
    ProposedAction,
    RecommendedDecision,
    SopStepReference,
    StructuredOutput,
    TerminalOutcome,
    TerminalStatus,
    UnresolvedConflict,
)
from incident_platform.output.validator import (
    INVALID_OUTPUT_FAILURE_CLASS,
    STRUCTURED_OUTPUT_VALIDATOR_VERSION,
    InvalidOutputContextError,
    OutputCandidate,
    OutputContext,
    OutputValidationResult,
    validate_structured_output,
)

__all__ = [
    "DECISION_TERMINAL_STATUS",
    "INVALID_OUTPUT_FAILURE_CLASS",
    "STRUCTURED_OUTPUT_SCHEMA_ID",
    "STRUCTURED_OUTPUT_SCHEMA_VERSION",
    "STRUCTURED_OUTPUT_VALIDATOR_VERSION",
    "SUPPORTED_STRUCTURED_OUTPUT_SCHEMA_VERSIONS",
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
    "TerminalOutcome",
    "TerminalStatus",
    "UnresolvedConflict",
    "dump_structured_output",
    "load_structured_output_json",
    "parse_structured_output",
    "validate_structured_output",
]

# Full2 entry points remain separate so legacy callers retain exact pilot1 behavior.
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
    FULL_OUTPUT_SCHEMA_VERSION,
    FullStructuredOutput,
    RawEvidenceOutputBasis,
    StateOutputBasis,
)
from incident_platform.output.full_validator import (
    ExecutionCounts,
    FullOutputContext,
    FullOutputValidationResult,
    InvalidFullOutputContextError,
    OutputValidationPolicy,
    VerificationClaim,
    validate_full_output,
)
from incident_platform.output.verifier import (
    ClaimAssessor,
    ClaimJudgment,
    ClaimVerificationResult,
    verify_claims,
)

__all__ += [
    "FULL_OUTPUT_SCHEMA_VERSION",
    "AcceptanceRecorder",
    "AcceptanceResult",
    "ClaimAssessor",
    "ClaimJudgment",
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
