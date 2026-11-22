"""Compatibility imports for the trusted Scenario HTTP interface."""

from incident_platform.ingestion.api_router import (
    DeliveryWire,
    EvidenceRequestError,
    EvidenceSubmissionValidationError,
    EvidenceSubmissionWire,
    create_evidence_router,
    parse_evidence_submission,
)
from incident_platform.ingestion.api_sink import (
    EvidenceApiProtocolError,
    EvidenceOutcomeUnknownError,
    EvidencePreSendError,
    ScenarioEvidenceApiSink,
)
from incident_platform.ingestion.submission_wire import (
    EVIDENCE_SUBMISSION_SCHEMA_ID,
    EVIDENCE_SUBMISSION_SCHEMA_VERSION,
    EVIDENCE_SUBMISSIONS_PATH,
    MAX_EVIDENCE_RESPONSE_VIOLATIONS,
    MAX_EVIDENCE_SUBMISSION_BYTES,
    SUPPORTED_EVIDENCE_SUBMISSION_SCHEMA_VERSIONS,
    evidence_submission_document,
)

__all__ = [
    "EVIDENCE_SUBMISSIONS_PATH",
    "EVIDENCE_SUBMISSION_SCHEMA_ID",
    "EVIDENCE_SUBMISSION_SCHEMA_VERSION",
    "MAX_EVIDENCE_RESPONSE_VIOLATIONS",
    "MAX_EVIDENCE_SUBMISSION_BYTES",
    "SUPPORTED_EVIDENCE_SUBMISSION_SCHEMA_VERSIONS",
    "DeliveryWire",
    "EvidenceApiProtocolError",
    "EvidenceOutcomeUnknownError",
    "EvidencePreSendError",
    "EvidenceRequestError",
    "EvidenceSubmissionValidationError",
    "EvidenceSubmissionWire",
    "ScenarioEvidenceApiSink",
    "create_evidence_router",
    "evidence_submission_document",
    "parse_evidence_submission",
]
