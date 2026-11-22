"""Shared evidence-submission wire constants and encoding."""

import json
from collections.abc import Mapping

from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery

EVIDENCE_SUBMISSION_SCHEMA_ID = "evidence_submission"
EVIDENCE_SUBMISSION_SCHEMA_VERSION = "1.0.0"
SUPPORTED_EVIDENCE_SUBMISSION_SCHEMA_VERSIONS = frozenset(
    {EVIDENCE_SUBMISSION_SCHEMA_VERSION}
)
EVIDENCE_SUBMISSIONS_PATH = "/v1/internal/evidence-submissions"
MAX_EVIDENCE_SUBMISSION_BYTES = 1024 * 1024
MAX_EVIDENCE_RESPONSE_VIOLATIONS = 256
INVALID_CONTENT_LENGTH_CODE = "INVALID_CONTENT_LENGTH"
REQUEST_TOO_LARGE_CODE = "REQUEST_TOO_LARGE"

def evidence_submission_document(
    record: AnyEvidenceRecord, delivery: EvidenceDelivery
) -> dict[str, object]:
    """Revalidate caller-owned inputs before building a detached envelope."""

    validated_delivery = EvidenceDelivery.model_validate(delivery)
    return submission_document(dump_evidence(record), validated_delivery)


def submission_document(
    record_document: Mapping[str, object], delivery: EvidenceDelivery
) -> dict[str, object]:
    """Build the envelope from already validated, detached record data."""

    return {
        "schema_id": EVIDENCE_SUBMISSION_SCHEMA_ID,
        "schema_version": EVIDENCE_SUBMISSION_SCHEMA_VERSION,
        "record": dict(record_document),
        "delivery": {
            "run_id": delivery.run_id,
            "scenario_id": delivery.scenario_id,
            "scenario_version": delivery.scenario_version,
            "event_id": delivery.event_id,
            "sequence": delivery.sequence,
        },
    }


def encode_submission_document(document: Mapping[str, object]) -> bytes:
    """Encode validated request data once so reconciliation reuses identical bytes."""

    return json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
