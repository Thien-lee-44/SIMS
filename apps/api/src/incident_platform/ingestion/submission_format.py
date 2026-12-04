"""Encode evidence submissions."""

import json
from collections.abc import Mapping
from enum import StrEnum

from incident_platform.evidence.loader import dump_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery


class EvidenceRequestKind(StrEnum):
    SUBMISSION = "evidence_submission"


EVIDENCE_SUBMISSIONS_PATH = "/internal/evidence"
MAX_EVIDENCE_SUBMISSION_BYTES = 1024 * 1024
MAX_EVIDENCE_RESPONSE_VIOLATIONS = 256
INVALID_CONTENT_LENGTH_CODE = "INVALID_CONTENT_LENGTH"
REQUEST_TOO_LARGE_CODE = "REQUEST_TOO_LARGE"


def evidence_submission_document(
    record: AnyEvidenceRecord, delivery: EvidenceDelivery
) -> dict[str, object]:
    """Check the record and delivery before making a separate request."""

    validated_delivery = EvidenceDelivery.model_validate(delivery)
    return submission_document(dump_evidence(record), validated_delivery)


def submission_document(
    record_document: Mapping[str, object], delivery: EvidenceDelivery
) -> dict[str, object]:
    """Build a request from the checked record and delivery."""

    return {
        "schema_id": EvidenceRequestKind.SUBMISSION,
        "record": dict(record_document),
        "delivery": {
            "run_id": delivery.run_id,
            "scenario_id": delivery.scenario_id,
            "scenario_input_id": delivery.scenario_input_id,
            "event_id": delivery.event_id,
            "sequence": delivery.sequence,
        },
    }


def encode_submission_document(document: Mapping[str, object]) -> bytes:
    """Encode the checked request once so a retry sends the same bytes."""

    return json.dumps(
        document,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
