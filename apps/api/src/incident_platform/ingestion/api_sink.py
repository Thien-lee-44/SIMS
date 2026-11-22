"""Scenario replay client for the trusted evidence ingestion endpoint."""

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

import httpx
from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.envelope import EnvelopeErrorCode
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import (
    STRICT_JSON_ERROR_CODES,
    InvalidJsonError,
    find_json_value_problem,
    is_safe_integer,
    strict_json_loads,
)
from incident_platform.evidence.loader import EvidenceValidationError
from incident_platform.ingestion.service import (
    EvidenceDelivery,
    delivery_validation_rejection,
    record_from_submission,
)
from incident_platform.ingestion.submission_wire import (
    EVIDENCE_SUBMISSIONS_PATH,
    INVALID_CONTENT_LENGTH_CODE,
    MAX_EVIDENCE_RESPONSE_VIOLATIONS,
    REQUEST_TOO_LARGE_CODE,
    encode_submission_document,
    submission_document,
)
from incident_platform.scenario.scheduler import EvidenceSubmission, SubmissionResult

_ATTEMPT_BACKSTOP_MIN_MARGIN_SECONDS = 0.25
_ATTEMPT_BACKSTOP_MARGIN_RATIO = 0.1
_ENVELOPE_ERROR_CODES = frozenset(code.value for code in EnvelopeErrorCode)
_SubmissionStatus = Literal["accepted", "duplicate", "rejected"]
_STABLE_ID_ADAPTER = TypeAdapter(StableId)


class EvidenceApiProtocolError(Exception):
    """The trusted endpoint replied outside the stable SubmissionResult contract."""


class EvidencePreSendError(RuntimeError):
    """Both bounded delivery attempts failed before request transmission."""


class EvidenceOutcomeUnknownError(RuntimeError):
    """At least one bounded attempt may have written, but no outcome was recovered."""


class _EvidenceAmbiguousResponseError(RuntimeError):
    """The reply cannot prove whether the request committed."""


@dataclass(frozen=True)
class _PreparedEvidenceRequest:
    body: bytes
    run_id: str
    event_id: str


def _prepare_submission_request(
    submission: EvidenceSubmission,
) -> _PreparedEvidenceRequest | SubmissionResult:
    """Validate and encode one Scenario delivery entirely off the event loop."""

    try:
        delivery = EvidenceDelivery.from_submission(submission)
    except ValidationError as exc:
        return delivery_validation_rejection(exc)
    try:
        record = record_from_submission(submission)
    except EvidenceValidationError as exc:
        return SubmissionResult("rejected", exc.to_dict())

    record_document = cast(
        Mapping[str, object],
        record.model_dump(mode="json", exclude_unset=True),
    )
    document = submission_document(record_document, delivery)
    return _PreparedEvidenceRequest(
        body=encode_submission_document(document),
        run_id=delivery.run_id,
        event_id=delivery.event_id,
    )


class ScenarioEvidenceApiSink:
    """Use the trusted API for Scenario replay with one bounded retry.

    Reuse the same request bytes for retries. The backstop is wider than the
    HTTPX phase deadline to preserve typed pre-send failures (evidence contract).
    """

    def __init__(self, client: httpx.AsyncClient, *, deadline_seconds: float) -> None:
        if (
            isinstance(deadline_seconds, bool)
            or not isinstance(deadline_seconds, (int, float))
        ):
            raise TypeError("deadline_seconds must be an int or float")
        try:
            normalized_deadline = float(deadline_seconds)
        except OverflowError as exc:
            raise ValueError("deadline_seconds must be positive and finite") from exc
        if not math.isfinite(normalized_deadline) or normalized_deadline <= 0:
            raise ValueError("deadline_seconds must be positive and finite")
        self._client = client
        self._deadline_seconds = normalized_deadline

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        prepared = await asyncio.to_thread(_prepare_submission_request, submission)
        if isinstance(prepared, SubmissionResult):
            return prepared

        ambiguous_failure = False
        for attempt in range(2):
            try:
                response = await self._post(prepared.body)
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.PoolTimeout,
                httpx.UnsupportedProtocol,
            ) as exc:
                if attempt == 0:
                    continue
                if ambiguous_failure:
                    raise EvidenceOutcomeUnknownError(
                        "evidence delivery outcome remains unknown after reconciliation"
                    ) from exc
                raise EvidencePreSendError(
                    "evidence delivery failed before transmission after retry"
                ) from exc
            except (TimeoutError, httpx.TransportError) as exc:
                ambiguous_failure = True
                if attempt == 0:
                    continue
                raise EvidenceOutcomeUnknownError(
                    "evidence delivery outcome remains unknown after reconciliation"
                ) from exc

            try:
                result = _submission_result_from_response(response)
            except _EvidenceAmbiguousResponseError as exc:
                ambiguous_failure = True
                if attempt == 0:
                    continue
                raise EvidenceOutcomeUnknownError(
                    "evidence delivery outcome remains unknown after reconciliation"
                ) from exc
            if ambiguous_failure and result.status == "duplicate" and result.detail == {
                "canonical_run_id": prepared.run_id,
                "canonical_event_id": prepared.event_id,
            }:
                # Scenario §11 requires a fresh run_id per execution attempt. Under
                # that invariant this duplicate proves the ambiguous predecessor in
                # this submit committed the same logical delivery.
                return SubmissionResult("accepted", {})
            return result

        raise AssertionError("two-attempt loop must always return or raise")

    async def _post(self, body: bytes) -> httpx.Response:
        timeout = httpx.Timeout(self._deadline_seconds)
        async with asyncio.timeout(_attempt_backstop_seconds(self._deadline_seconds)):
            return await self._client.post(
                EVIDENCE_SUBMISSIONS_PATH,
                content=body,
                headers={"content-type": "application/json"},
                timeout=timeout,
            )


def _attempt_backstop_seconds(deadline_seconds: float) -> float:
    margin = max(
        _ATTEMPT_BACKSTOP_MIN_MARGIN_SECONDS,
        deadline_seconds * _ATTEMPT_BACKSTOP_MARGIN_RATIO,
    )
    return deadline_seconds + margin


def _submission_result_from_response(response: httpx.Response) -> SubmissionResult:
    if 500 <= response.status_code < 600:
        raise _EvidenceAmbiguousResponseError("endpoint returned a server error")
    try:
        decoded = strict_json_loads(response.content)
    except InvalidJsonError as exc:
        raise _EvidenceAmbiguousResponseError("endpoint response is not strict JSON") from exc
    if not isinstance(decoded, Mapping):
        raise EvidenceApiProtocolError("endpoint response is not an object")
    if set(decoded) != {"status", "detail"}:
        raise EvidenceApiProtocolError("endpoint response has unexpected fields")
    status = decoded.get("status")
    detail = decoded.get("detail")
    if (
        not isinstance(status, str)
        or status not in {"accepted", "duplicate", "rejected"}
        or not isinstance(detail, dict)
    ):
        raise EvidenceApiProtocolError("endpoint response does not contain a SubmissionResult")
    problem = find_json_value_problem(detail)
    if problem is not None:
        raise EvidenceApiProtocolError("endpoint response detail is not JSON")
    result_status = cast(_SubmissionStatus, status)
    expected_status = _expected_response_status(result_status, detail)
    if expected_status is None:
        raise EvidenceApiProtocolError("endpoint response detail does not match its result")
    if response.status_code != expected_status:
        raise EvidenceApiProtocolError("endpoint response status code does not match its result")
    return SubmissionResult(result_status, cast(dict[str, object], detail))


def _expected_response_status(
    status: _SubmissionStatus, detail: dict[str, object]
) -> int | None:
    if status == "accepted":
        return 201 if detail == {} else None
    if status == "duplicate":
        return 200 if _canonical_delivery_detail(detail) else None
    return _rejected_response_status(detail)


def _rejected_response_status(detail: dict[str, object]) -> int | None:
    code = detail.get("code")
    if code == "EVIDENCE_ID_CONFLICT":
        canonical = {key: value for key, value in detail.items() if key != "code"}
        if set(detail) == {"code", "canonical_run_id", "canonical_event_id"} and (
            _canonical_delivery_detail(canonical)
        ):
            return 409
        return None
    if not isinstance(code, str):
        return 422 if _validation_rejection_detail(detail) else None
    if not _coded_rejection_detail_matches(code, detail):
        return None
    if code == REQUEST_TOO_LARGE_CODE:
        return 413
    if code == INVALID_CONTENT_LENGTH_CODE or code in STRICT_JSON_ERROR_CODES:
        return 400
    if code in _ENVELOPE_ERROR_CODES:
        return 422
    return None


def _coded_rejection_detail_matches(code: str, detail: dict[str, object]) -> bool:
    if code == REQUEST_TOO_LARGE_CODE or code == INVALID_CONTENT_LENGTH_CODE:
        return _message_rejection_detail(detail)
    if code in STRICT_JSON_ERROR_CODES:
        return _message_rejection_detail(detail)
    if code not in _ENVELOPE_ERROR_CODES:
        return False
    if code == EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION.value:
        supported = detail.get("supported_schema_versions")
        return (
            set(detail)
            == {
                "code",
                "schema_id",
                "received_schema_version",
                "supported_schema_versions",
            }
            and isinstance(detail.get("schema_id"), str)
            and bool(detail["schema_id"])
            and isinstance(detail.get("received_schema_version"), str)
            and bool(detail["received_schema_version"])
            and isinstance(supported, list)
            and bool(supported)
            and all(isinstance(item, str) and bool(item) for item in supported)
        )
    return set(detail) == {"code", "schema_id"}


def _message_rejection_detail(detail: dict[str, object]) -> bool:
    return (
        set(detail) == {"code", "message"}
        and isinstance(detail.get("message"), str)
        and bool(detail["message"])
    )


def _validation_rejection_detail(detail: dict[str, object]) -> bool:
    violations = detail.get("violations")
    keys = set(detail)
    if keys == {"schema_id", "violations"}:
        expected_count: int | None = None
    elif keys == {"schema_id", "violations", "truncated"}:
        if detail.get("truncated") is not True:
            return False
        expected_count = MAX_EVIDENCE_RESPONSE_VIOLATIONS
    else:
        return False
    return (
        isinstance(detail.get("schema_id"), str)
        and bool(detail["schema_id"])
        and isinstance(violations, list)
        and bool(violations)
        and len(violations) <= MAX_EVIDENCE_RESPONSE_VIOLATIONS
        and (expected_count is None or len(violations) == expected_count)
        and all(_is_violation(item) for item in violations)
    )


def _canonical_delivery_detail(detail: dict[str, object]) -> bool:
    return set(detail) == {"canonical_run_id", "canonical_event_id"} and all(
        _is_stable_id(detail[key])
        for key in ("canonical_run_id", "canonical_event_id")
    )


def _is_stable_id(value: object) -> bool:
    try:
        _STABLE_ID_ADAPTER.validate_python(value)
    except ValidationError:
        return False
    return True


def _is_violation(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"code", "loc", "message"}:
        return False
    loc = value["loc"]
    return (
        isinstance(value["code"], str)
        and bool(value["code"])
        and isinstance(loc, list)
        and all(_is_violation_location(item) for item in loc)
        and isinstance(value["message"], str)
    )


def _is_violation_location(value: object) -> bool:
    if isinstance(value, str):
        return True
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    return is_safe_integer(value)
