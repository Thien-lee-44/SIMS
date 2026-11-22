"""Trusted Scenario HTTP boundary (scenario contract §10)."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Literal, cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from incident_platform.contracts.envelope import EnvelopeError, check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.evidence.loader import EvidenceValidationError, parse_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery, EvidenceIngestionService
from incident_platform.ingestion.submission_wire import (
    EVIDENCE_SUBMISSION_SCHEMA_ID,
    EVIDENCE_SUBMISSIONS_PATH,
    INVALID_CONTENT_LENGTH_CODE,
    MAX_EVIDENCE_RESPONSE_VIOLATIONS,
    MAX_EVIDENCE_SUBMISSION_BYTES,
    REQUEST_TOO_LARGE_CODE,
    SUPPORTED_EVIDENCE_SUBMISSION_SCHEMA_VERSIONS,
)
from incident_platform.scenario.scheduler import SubmissionResult

_SubmissionStatus = Literal["accepted", "duplicate", "rejected"]
_RESULT_STATUS_CODES: dict[_SubmissionStatus, int] = {
    "accepted": 201,
    "duplicate": 200,
    "rejected": 422,
}


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DeliveryWire(EvidenceDelivery):
    """Non-canonical metadata supplied by the trusted Scenario replay channel."""


class EvidenceSubmissionWire(_WireModel):
    """The versioned API request; ``record`` keeps its own EvidenceRecord envelope."""

    schema_id: Literal["evidence_submission"]
    schema_version: Literal["1.0.0"]
    record: dict[str, JsonValue]
    delivery: DeliveryWire


class EvidenceSubmissionValidationError(ArtifactRejectedError):
    """Structured outer-envelope or delivery-metadata rejection."""

    def __init__(self, violations: list[ContractViolation]) -> None:
        super().__init__(f"{len(violations)} contract violation(s)")
        self._violations = violations

    def to_dict(self) -> dict[str, object]:
        return _bounded_validation_detail(
            EVIDENCE_SUBMISSION_SCHEMA_ID, self._violations
        )


class EvidenceRequestError(ArtifactRejectedError):
    """Request framing or size rejection before JSON decoding."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message}


async def _bounded_request_body(request: Request) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            declared_size = int(declared)
        except ValueError as exc:
            raise EvidenceRequestError(
                INVALID_CONTENT_LENGTH_CODE, "content-length must be a non-negative integer"
            ) from exc
        if declared_size < 0:
            raise EvidenceRequestError(
                INVALID_CONTENT_LENGTH_CODE, "content-length must be a non-negative integer"
            )
        if declared_size > MAX_EVIDENCE_SUBMISSION_BYTES:
            raise EvidenceRequestError(
                REQUEST_TOO_LARGE_CODE,
                f"request body exceeds {MAX_EVIDENCE_SUBMISSION_BYTES} bytes",
            )

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_EVIDENCE_SUBMISSION_BYTES:
            raise EvidenceRequestError(
                REQUEST_TOO_LARGE_CODE,
                f"request body exceeds {MAX_EVIDENCE_SUBMISSION_BYTES} bytes",
            )
        body.extend(chunk)
    return bytes(body)


def parse_evidence_submission(
    raw: str | bytes, *, max_violations: int | None = None
) -> tuple[AnyEvidenceRecord, EvidenceDelivery]:
    """Decode and fully validate the submission, with complete diagnostics by default."""

    decoded = strict_json_loads(raw)
    if not isinstance(decoded, Mapping):
        raise EvidenceSubmissionValidationError(
            [ContractViolation("NOT_AN_OBJECT", (), "expected a JSON object")]
        )
    artifact = cast(Mapping[str, object], decoded)
    check_envelope(
        artifact,
        EVIDENCE_SUBMISSION_SCHEMA_ID,
        SUPPORTED_EVIDENCE_SUBMISSION_SCHEMA_VERSIONS,
    )
    try:
        wire = EvidenceSubmissionWire.model_validate(artifact)
    except ValidationError as exc:
        raise EvidenceSubmissionValidationError(
            violations_from_pydantic(exc, max_violations=max_violations)
        ) from exc
    record = parse_evidence(wire.record, max_violations=max_violations)
    return record, EvidenceDelivery(
        run_id=wire.delivery.run_id,
        scenario_id=wire.delivery.scenario_id,
        scenario_version=wire.delivery.scenario_version,
        event_id=wire.delivery.event_id,
        sequence=wire.delivery.sequence,
    )


def _response(result: SubmissionResult, status_code: int | None = None) -> JSONResponse:
    code = status_code if status_code is not None else _RESULT_STATUS_CODES[result.status]
    if result.status == "rejected" and result.detail.get("code") == "EVIDENCE_ID_CONFLICT":
        code = 409
    return JSONResponse(
        status_code=code, content={"status": result.status, "detail": result.detail}
    )


def _decode_evidence_request(
    body: bytes,
) -> tuple[AnyEvidenceRecord, EvidenceDelivery] | JSONResponse:
    """Keep rejected input, chained exceptions and response encoding in the worker."""
    try:
        return parse_evidence_submission(
            body,
            # One extra diagnostic preserves the exact truncated marker.
            max_violations=MAX_EVIDENCE_RESPONSE_VIOLATIONS + 1,
        )
    except InvalidJsonError as exc:
        return _response(SubmissionResult("rejected", exc.to_dict()), 400)
    except (EnvelopeError, EvidenceSubmissionValidationError) as exc:
        return _response(SubmissionResult("rejected", exc.to_dict()), 422)
    except EvidenceValidationError as exc:
        detail = _bounded_validation_detail("evidence_record", exc.violations)
        return _response(SubmissionResult("rejected", detail), 422)


def create_evidence_router(service: EvidenceIngestionService) -> APIRouter:
    """Create a router bound to one application-owned ingestion service instance."""

    router = APIRouter(tags=["evidence"])

    @router.post(EVIDENCE_SUBMISSIONS_PATH, status_code=201)
    async def ingest_evidence(request: Request) -> JSONResponse:
        try:
            body = await _bounded_request_body(request)
        except EvidenceRequestError as exc:
            status_code = 413 if exc.code == REQUEST_TOO_LARGE_CODE else 400
            return _response(SubmissionResult("rejected", exc.to_dict()), status_code)
        # Returning an encoded rejection avoids transferring the parser's large
        # exception/traceback graph into the event loop's Future and later GC.
        prepared = await asyncio.to_thread(_decode_evidence_request, body)
        if isinstance(prepared, JSONResponse):
            return prepared
        record, delivery = prepared
        return _response(await service.ingest(record, delivery))

    return router


def _bounded_validation_detail(
    schema_id: str, violations: Sequence[ContractViolation]
) -> dict[str, object]:
    reported = violations[:MAX_EVIDENCE_RESPONSE_VIOLATIONS]
    detail: dict[str, object] = {
        "schema_id": schema_id,
        "violations": [violation.to_dict() for violation in reported],
    }
    if len(violations) > MAX_EVIDENCE_RESPONSE_VIOLATIONS:
        detail["truncated"] = True
    return detail
