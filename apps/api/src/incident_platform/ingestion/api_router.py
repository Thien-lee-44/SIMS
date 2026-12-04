"""Receive evidence through the route used by the scenario runner."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Literal, cast

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import (
    EVIDENCE_ID_CONFLICT,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.evidence.loader import EvidenceValidationError, parse_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.ingestion.service import EvidenceDelivery
from incident_platform.ingestion.submission_format import (
    EVIDENCE_SUBMISSIONS_PATH,
    INVALID_CONTENT_LENGTH_CODE,
    MAX_EVIDENCE_RESPONSE_VIOLATIONS,
    MAX_EVIDENCE_SUBMISSION_BYTES,
    REQUEST_TOO_LARGE_CODE,
    EvidenceRequestKind,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.scenario.scheduler import (
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    SubmissionResult,
)

_SubmissionStatus = Literal["accepted", "duplicate", "rejected"]
_RESULT_STATUS_CODES: dict[_SubmissionStatus, int] = {
    SUBMISSION_ACCEPTED: 201,
    SUBMISSION_DUPLICATE: 200,
    SUBMISSION_REJECTED: 422,
}


class _WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DeliveryWire(EvidenceDelivery):
    """Delivery details supplied by the scenario runner."""


class EvidenceSubmissionWire(_WireModel):
    """Check the request fields before reading the evidence record."""

    schema_id: Literal[EvidenceRequestKind.SUBMISSION]
    record: dict[str, JsonValue]
    delivery: DeliveryWire


class EvidenceSubmissionValidationError(ArtifactRejectedError):
    """Structured outer-envelope or delivery-metadata rejection."""

    def __init__(self, violations: list[ContractViolation]) -> None:
        super().__init__(f"{len(violations)} contract violation(s)")
        self._violations = violations

    def to_dict(self) -> dict[str, object]:
        return _limit_error_list(
            EvidenceRequestKind.SUBMISSION, self._violations
        )


class EvidenceRequestError(ArtifactRejectedError):
    """Request framing or size rejection before JSON decoding."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message}


async def _read_body_with_limit(request: Request) -> bytes:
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
    """Decode and fully validate the submission, returning all validation errors by default."""

    decoded = strict_json_loads(raw)
    if not isinstance(decoded, Mapping):
        raise EvidenceSubmissionValidationError(
            [ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object")]
        )
    artifact = cast(Mapping[str, object], decoded)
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
        scenario_input_id=wire.delivery.scenario_input_id,
        event_id=wire.delivery.event_id,
        sequence=wire.delivery.sequence,
    )


def _response(result: SubmissionResult, status_code: int | None = None) -> JSONResponse:
    code = status_code if status_code is not None else _RESULT_STATUS_CODES[result.status]
    if result.status == SUBMISSION_REJECTED and result.detail.get("code") == EVIDENCE_ID_CONFLICT:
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
            # One extra error entry shows that the list was cut short.
            max_violations=MAX_EVIDENCE_RESPONSE_VIOLATIONS + 1,
        )
    except InvalidJsonError as exc:
        return _response(SubmissionResult(SUBMISSION_REJECTED, exc.to_dict()), 400)
    except (EnvelopeError, EvidenceSubmissionValidationError) as exc:
        return _response(SubmissionResult(SUBMISSION_REJECTED, exc.to_dict()), 422)
    except EvidenceValidationError as exc:
        detail = _limit_error_list(exc.kind, exc.violations)
        return _response(SubmissionResult(SUBMISSION_REJECTED, detail), 422)


type IngestEvidence = Callable[[AnyEvidenceRecord, EvidenceDelivery], Awaitable[SubmissionResult]]


def create_evidence_router(ingest: IngestEvidence) -> APIRouter:
    """Send evidence submissions to the service provided by the application."""

    router = APIRouter(tags=["evidence"])

    @router.post(EVIDENCE_SUBMISSIONS_PATH, status_code=201)
    async def ingest_evidence(request: Request) -> Response:
        try:
            body = await _read_body_with_limit(request)
        except EvidenceRequestError as exc:
            status_code = 413 if exc.code == REQUEST_TOO_LARGE_CODE else 400
            return _response(SubmissionResult(SUBMISSION_REJECTED, exc.to_dict()), status_code)
        # Returning an encoded rejection avoids transferring the parser's large
        # exception/traceback graph into the event loop's Future and later GC.
        prepared = await asyncio.to_thread(_decode_evidence_request, body)
        if isinstance(prepared, JSONResponse):
            return prepared
        record, delivery = prepared
        try:
            return _response(await ingest(record, delivery))
        except PersistenceError:
            # The database error can include private row data in its cause.
            return PlainTextResponse("Internal Server Error", status_code=500)

    return router


def _limit_error_list(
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
