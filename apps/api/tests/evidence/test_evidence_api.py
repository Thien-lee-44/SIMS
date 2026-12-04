"""Check evidence submitted by trusted scenario clients."""

import asyncio
import copy
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from threading import Event, get_ident

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from scenario_evidence_test_data import (
    CASE_START_TIME,
    SCENARIO_ROOT,
    EvidenceDeliveryCase,
    evidence_delivery_cases,
)

from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    INVALID_JSON,
    strict_json_loads,
)
from incident_platform.evidence.loader import EvidenceValidationError
from incident_platform.ingestion import api_router, evidence_api_client, submission_format
from incident_platform.ingestion.evidence_api_client import (
    EvidenceApiProtocolError,
    EvidenceOutcomeUnknownError,
    EvidencePreSendError,
    ScenarioEvidenceApiClient,
)
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceIngestionService,
    EvidenceRegistration,
    InMemoryEvidenceStore,
    record_from_submission,
)
from incident_platform.ingestion.submission_format import (
    EVIDENCE_SUBMISSIONS_PATH,
    MAX_EVIDENCE_RESPONSE_VIOLATIONS,
    MAX_EVIDENCE_SUBMISSION_BYTES,
    evidence_submission_document,
)
from incident_platform.main import create_app
from incident_platform.persistence.errors import PersistenceError
from incident_platform.scenario.case_sets import SMOKE_IN_ROOM
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.runner import RunRequest, run_scenario
from incident_platform.scenario.scheduler import (
    REPLAY_COMPLETED,
    REPLAY_FAILED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
    replay,
)

RUNS = evidence_delivery_cases()


def test_existing_http_imports_match_the_router_and_evidence_client() -> None:
    assert ScenarioEvidenceApiClient is evidence_api_client.ScenarioEvidenceApiClient
    assert EvidenceOutcomeUnknownError is evidence_api_client.EvidenceOutcomeUnknownError
    assert evidence_submission_document is submission_format.evidence_submission_document


async def test_default_app_does_not_mount_the_trusted_ingestion_route() -> None:
    async with _client(create_app()) as client:
        response = await client.post(EVIDENCE_SUBMISSIONS_PATH, json={})
    assert response.status_code == 404


def test_injected_ingestion_service_requires_explicit_opt_in() -> None:
    with pytest.raises(ValueError, match="enable_scenario_ingestion"):
        create_app(EvidenceIngestionService(InMemoryEvidenceStore()).ingest)


def test_enabled_ingestion_requires_a_service() -> None:
    with pytest.raises(ValueError, match="Provide an evidence ingestion service"):
        create_app(enable_scenario_ingestion=True)


async def test_storage_failure_keeps_private_database_details_out_of_the_response() -> None:
    class FailingStore(InMemoryEvidenceStore):
        async def register(self, accepted: AcceptedEvidence, identity: str) -> EvidenceRegistration:
            raise PersistenceError("STORAGE_OPERATION_FAILED", "database operation failed") from (
                ValueError("sample-private-row")
            )

    async with _client(_ingestion_app(FailingStore())) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH, json=_document(RUNS[0].submissions[0]),
        )
    assert response.status_code == 500
    assert response.text == "Internal Server Error"


async def test_route_decodes_request_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = get_ident()
    decoder_thread: int | None = None
    decoder_limit: int | None = None
    original = api_router.parse_evidence_submission

    def recording_decoder(
        raw: str | bytes, *, max_violations: int | None = None,
    ) -> tuple[object, EvidenceDelivery]:
        nonlocal decoder_thread, decoder_limit
        decoder_thread = get_ident()
        decoder_limit = max_violations
        return original(raw, max_violations=max_violations)

    monkeypatch.setattr(api_router, "parse_evidence_submission", recording_decoder)
    async with _client(_ingestion_app(InMemoryEvidenceStore())) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH, json=_document(RUNS[0].submissions[0])
        )

    assert response.status_code == 201
    assert decoder_thread is not None and decoder_thread != event_loop_thread
    assert decoder_limit == MAX_EVIDENCE_RESPONSE_VIOLATIONS + 1


async def test_route_renders_and_releases_validation_errors_in_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread = get_ident()
    decoder_thread: int | None = None
    rendered_threads: list[int] = []
    cleanup_threads: list[int] = []
    original_decoder = api_router.parse_evidence_submission
    original_response = api_router._response

    class CleanupProbe:
        def __del__(self) -> None:
            cleanup_threads.append(get_ident())

    def recording_decoder(
        raw: str | bytes, *, max_violations: int | None = None,
    ) -> tuple[object, EvidenceDelivery]:
        nonlocal decoder_thread
        decoder_thread = get_ident()
        try:
            return original_decoder(raw, max_violations=max_violations)
        except EvidenceValidationError as exc:
            # Track the real chained Pydantic exception, without keeping it.
            exc.__dict__["cleanup_probe"] = CleanupProbe()
            raise

    def recording_response(
        result: SubmissionResult, status_code: int | None = None,
    ) -> JSONResponse:
        rendered_threads.append(get_ident())
        return original_response(result, status_code)

    monkeypatch.setattr(api_router, "parse_evidence_submission", recording_decoder)
    monkeypatch.setattr(api_router, "_response", recording_response)
    document = _document(RUNS[0].submissions[0])
    record = document["record"]
    assert isinstance(record, dict)
    record["entity_refs"] = [f"bad ref {index}" for index in range(10_000)]

    async with _client(_ingestion_app(InMemoryEvidenceStore())) as client:
        response = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=document)

    assert response.status_code == 422
    assert decoder_thread is not None and decoder_thread != loop_thread
    assert rendered_threads == cleanup_threads == [decoder_thread]


async def test_evidence_client_prepares_and_encodes_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = get_ident()
    preparation_thread: int | None = None
    original = evidence_api_client._prepare_submission_request

    def recording_prepare(
        submission: EvidenceSubmission,
    ) -> object:
        nonlocal preparation_thread
        preparation_thread = get_ident()
        prepared = original(submission)
        if not isinstance(prepared, SubmissionResult):
            strict_json_loads(prepared.body)
        return prepared

    monkeypatch.setattr(evidence_api_client, "_prepare_submission_request", recording_prepare)

    async def handler(request: httpx.Request) -> httpx.Response:
        strict_json_loads(request.content)
        return httpx.Response(
            201,
            json={"status": "accepted", "detail": {}},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert preparation_thread is not None and preparation_thread != event_loop_thread


def test_submission_document_matches_the_evidence_client_request() -> None:
    submission = RUNS[0].submissions[0]
    expected = _document(submission)
    prepared = evidence_api_client._prepare_submission_request(submission)

    assert not isinstance(prepared, SubmissionResult)
    assert strict_json_loads(prepared.body) == expected


def test_public_submission_document_revalidates_delivery() -> None:
    submission = RUNS[0].submissions[0]
    delivery = EvidenceDelivery.from_submission(submission).model_copy(
        update={"run_id": "", "sequence": -1}
    )

    with pytest.raises(ValidationError):
        evidence_submission_document(record_from_submission(submission), delivery)


async def test_cancelled_request_preparation_sends_no_http_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = Event()
    release = Event()
    requests = 0
    original = evidence_api_client._prepare_submission_request

    def blocking_prepare(submission: EvidenceSubmission) -> object:
        started.set()
        assert release.wait(timeout=2)
        return original(submission)

    monkeypatch.setattr(evidence_api_client, "_prepare_submission_request", blocking_prepare)

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(
            201,
            json={"status": "accepted", "detail": {}},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        task = asyncio.create_task(
            ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )
        )
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert requests == 0


@pytest.mark.parametrize(
    "run",
    RUNS,
    ids=lambda run: f"{run.scenario_id}-{run.condition}",
)
async def test_all_family_condition_cells_cross_the_api(run: EvidenceDeliveryCase) -> None:
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)
    loaded = load_scenario_run(SCENARIO_ROOT, run.scenario_id, "sensor_and_staff_reports", run.condition)

    async with _client(app) as client:
        result = await replay(
            loaded,
            ScenarioEvidenceApiClient(client, deadline_seconds=1.0),
            ReplayConfig(CASE_START_TIME, "unpaced"),
            run_id=f"api-{loaded.context.scenario_instance_id}",
        )

    statuses = [outcome.result.status for outcome in result.outcomes]
    expected = ["duplicate" if _seen_before(run, index) else "accepted" for index in range(len(run.submissions))]
    assert result.status == REPLAY_COMPLETED
    assert statuses == expected
    assert len(store.accepted) == len({item.evidence_input.evidence_id for item in run.submissions})


async def test_all_families_and_conditions_use_the_same_intake() -> None:
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)
    catalog = load_seed_catalog(SCENARIO_ROOT)
    run_ids: set[str] = set()

    async with _client(app) as client:
        evidence_client = ScenarioEvidenceApiClient(client, deadline_seconds=1.0)
        for run in RUNS:
            run_id = f"api-run-{run.scenario_id}-{run.condition}"
            scenario_input_id = run.submissions[0].scenario_input_id
            record = await run_scenario(
                catalog,
                RunRequest(run.scenario_id, scenario_input_id, run.condition),
                evidence_client,
                ReplayConfig(CASE_START_TIME, "unpaced"),
                new_run_id=lambda run_id=run_id: run_id,
            )

            assert record.run_id not in run_ids
            run_ids.add(record.run_id)
            expected_statuses = [
                "duplicate" if _seen_before(run, index) else "accepted"
                for index in range(len(run.submissions))
            ]
            assert record.execution_status == REPLAY_COMPLETED
            assert record.failure_class is None
            assert [(item.event_id, item.sequence) for item in record.outcomes] == [
                (item.event_id, item.sequence) for item in run.submissions
            ]
            assert [item.result.status for item in record.outcomes] == expected_statuses

            expected_evidence_ids = {
                item.evidence_input.evidence_id for item in run.submissions
            }
            saved_records = [
                item for item in store.accepted if item.delivery.run_id == record.run_id
            ]
            assert len(saved_records) == len(expected_evidence_ids)
            assert {item.record.evidence_id for item in saved_records} == expected_evidence_ids
            json.dumps(record.to_dict())

    assert len(run_ids) == len(RUNS)


async def test_evidence_api_client_keeps_duplicate_results_without_a_retry() -> None:
    loaded = load_scenario_run(SCENARIO_ROOT, SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)
    store = InMemoryEvidenceStore()

    async with _client(_ingestion_app(store)) as client:
        evidence_client = ScenarioEvidenceApiClient(client, deadline_seconds=1.0)
        first = await replay(
            loaded, evidence_client, ReplayConfig(CASE_START_TIME, "unpaced"), run_id="api-run-a"
        )
        independent = await replay(
            loaded, evidence_client, ReplayConfig(CASE_START_TIME, "unpaced"), run_id="api-run-b"
        )
        repeated = await replay(
            loaded, evidence_client, ReplayConfig(CASE_START_TIME, "unpaced"), run_id="api-run-a"
        )

    assert [item.result.status for item in first.outcomes] == [
        "accepted" for _ in loaded.events
    ]
    assert [item.result.status for item in independent.outcomes] == [
        "accepted" for _ in loaded.events
    ]
    assert [item.result.status for item in repeated.outcomes] == [
        "duplicate" for _ in loaded.events
    ]


async def test_delayed_delivery_keeps_its_observed_and_received_timestamps() -> None:
    run = next(item for item in RUNS if item.condition == "delayed")
    submission = run.submissions[-1]
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        response = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=_document(submission))

    assert response.status_code == 201
    assert store.accepted[0].record.observed_at == submission.observed_at
    assert store.accepted[0].record.received_at == submission.received_at


async def test_duplicate_submission_creates_one_record_and_returns_its_ids() -> None:
    submission = RUNS[0].submissions[0]
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        accepted = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=_document(submission))
        redelivery = replace(submission, event_id="deliver_report_again", sequence=2)
        duplicate = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=_document(redelivery))

    assert accepted.status_code == 201
    assert duplicate.status_code == 200
    assert duplicate.json() == {
        "status": "duplicate",
        "detail": {
            "saved_run_id": submission.run_id,
            "saved_event_id": submission.event_id,
        },
    }
    assert len(store.accepted) == 1


async def test_conflicting_evidence_identity_returns_conflict() -> None:
    submission = RUNS[0].submissions[0]
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)
    conflicting = _document(submission)
    conflicting["record"] = copy.deepcopy(conflicting["record"])
    assert isinstance(conflicting["record"], dict)
    conflicting["record"]["payload"] = {"conflicting": True}

    async with _client(app) as client:
        first = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=_document(submission))
        second = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=conflicting)

    assert first.status_code == 201
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "EVIDENCE_ID_CONFLICT"
    assert len(store.accepted) == 1


@pytest.mark.parametrize(
    ("change", "schema_id", "code"),
    [
        (
            lambda record: record.update(entity_refs=["not a stable reference"]),
            "evidence_with_source",
            "string_pattern_mismatch",
        ),
        (
            lambda record: record.update(received_at="2026-10-15T09:00:00.000000Z"),
            "evidence_with_source",
            "OBSERVED_AFTER_RECEIVED",
        ),
        (
            lambda record: record.update(schema_id="unknown_record"),
            None,
            "UNKNOWN_SCHEMA_ID",
        ),
        (
            lambda record: record.update(schema_version="unexpected_format"),
            "evidence_with_source",
            "extra_forbidden",
        ),
    ],
    ids=["reference", "timestamp", "unknown-kind", "old-record-field"],
)
async def test_invalid_record_errors_are_structured(
    change: Callable[[dict[str, object]], None], schema_id: str | None, code: str
) -> None:
    submission = RUNS[0].submissions[0]
    document = _document(submission)
    record = document["record"]
    assert isinstance(record, dict)
    change(record)
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        response = await client.post(EVIDENCE_SUBMISSIONS_PATH, json=document)

    assert response.status_code == 422
    detail = response.json()["detail"]
    if schema_id is not None:
        assert detail["schema_id"] == schema_id
        assert code in [violation["code"] for violation in detail["violations"]]
    else:
        assert detail["code"] == code
    assert store.accepted == ()


async def test_duplicate_json_key_is_rejected_before_service_registration() -> None:
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content='{"schema_id":"evidence_submission","schema_id":"evidence_submission"}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json() == {
        "status": "rejected",
        "detail": {"code": DUPLICATE_JSON_KEY, "message": "duplicate object key 'schema_id'"},
    }
    assert store.accepted == ()


async def test_request_body_over_limit_is_rejected_before_registration() -> None:
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async def oversized_body() -> AsyncIterator[bytes]:
        yield b"{"
        yield b"x" * MAX_EVIDENCE_SUBMISSION_BYTES

    async with _client(app) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content=oversized_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "REQUEST_TOO_LARGE"
    assert store.accepted == ()


async def test_declared_oversized_body_is_rejected_before_streaming() -> None:
    store = InMemoryEvidenceStore()
    async with _client(_ingestion_app(store)) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content=b"{}",
            headers={
                "content-type": "application/json",
                "content-length": str(MAX_EVIDENCE_SUBMISSION_BYTES + 1),
            },
        )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "REQUEST_TOO_LARGE"
    assert store.accepted == ()


@pytest.mark.parametrize("content_length", ["not-a-number", "-1"])
async def test_invalid_content_length_is_a_structured_bad_request(
    content_length: str,
) -> None:
    store = InMemoryEvidenceStore()
    async with _client(_ingestion_app(store)) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content=b"{}",
            headers={
                "content-type": "application/json",
                "content-length": content_length,
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "INVALID_CONTENT_LENGTH"
    assert store.accepted == ()


@pytest.mark.parametrize("count", [255, 256, 257])
@pytest.mark.parametrize("invalid_section", ["record", "submission"])
async def test_limiting_error_details_keeps_the_validation_response(
    count: int, invalid_section: str,
) -> None:
    document = _document(RUNS[0].submissions[0])
    if invalid_section == "record":
        record = document["record"]
        assert isinstance(record, dict)
        record["entity_refs"] = [f"bad ref {index}" for index in range(count)]
    else:
        document.update({f"unexpected-{index}": None for index in range(count)})
    raw = json.dumps(document).encode()
    # The public parser keeps its full-error default; only HTTP opts into a limit.
    with pytest.raises(
        (EvidenceValidationError, api_router.EvidenceSubmissionValidationError)
    ) as caught:
        api_router.parse_evidence_submission(raw)
    expected = caught.value.to_dict()
    if isinstance(caught.value, EvidenceValidationError):
        assert len(caught.value.violations) == count
        expected["violations"] = [
            violation.to_dict()
            for violation in caught.value.violations[:MAX_EVIDENCE_RESPONSE_VIOLATIONS]
        ]
    else:
        assert str(caught.value) == f"{count} contract violation(s)"
    if count > MAX_EVIDENCE_RESPONSE_VIOLATIONS:
        expected["truncated"] = True
    store = InMemoryEvidenceStore()

    async with _client(_ingestion_app(store)) as client:
        response = await client.post(EVIDENCE_SUBMISSIONS_PATH, content=raw)

    assert response.status_code == 422
    assert response.json() == {"status": "rejected", "detail": expected}
    assert store.accepted == ()


async def test_validation_returns_at_most_the_configured_error_count() -> None:
    submission = RUNS[0].submissions[0]
    document = _document(submission)
    record = document["record"]
    assert isinstance(record, dict)
    record["entity_refs"] = [f"bad ref {index}" for index in range(10_000)]
    raw = json.dumps(document, separators=(",", ":")).encode()
    assert len(raw) < MAX_EVIDENCE_SUBMISSION_BYTES

    loop = asyncio.get_running_loop()
    gaps: list[float] = []
    stop = asyncio.Event()

    async def ticker() -> None:
        previous = loop.time()
        while not stop.is_set():
            await asyncio.sleep(0.001)
            now = loop.time()
            gaps.append(now - previous)
            previous = now

    task = asyncio.create_task(ticker())
    await asyncio.sleep(0)
    try:
        async with _client(_ingestion_app(InMemoryEvidenceStore())) as client:
            response = await client.post(
                EVIDENCE_SUBMISSIONS_PATH,
                content=raw,
                headers={"content-type": "application/json"},
            )
    finally:
        stop.set()
        await task

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["schema_id"] == "evidence_with_source"
    assert detail["truncated"] is True
    assert len(detail["violations"]) == MAX_EVIDENCE_RESPONSE_VIOLATIONS
    assert len(response.content) < len(raw)
    assert gaps
    assert max(gaps) < 0.1


async def test_request_body_at_limit_reaches_contract_validation() -> None:
    submission = RUNS[0].submissions[0]
    raw = json.dumps(_document(submission), separators=(",", ":")).encode()
    raw += b" " * (MAX_EVIDENCE_SUBMISSION_BYTES - len(raw))
    store = InMemoryEvidenceStore()

    async with _client(_ingestion_app(store)) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content=raw,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 201
    assert len(store.accepted) == 1


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("[]", NOT_AN_OBJECT),
        (
            (
                '{"schema_id":"evidence_submission",'
                '"record":{},"delivery":{"run_id":"run-1"}}'
            ),
            "missing",
        ),
    ],
    ids=["non-object", "invalid-delivery"],
)
async def test_invalid_outer_submission_is_structured(
    content: str, code: str
) -> None:
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        response = await client.post(
            EVIDENCE_SUBMISSIONS_PATH,
            content=content,
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["schema_id"] == "evidence_submission"
    assert code in [violation["code"] for violation in detail["violations"]]
    assert store.accepted == ()


async def test_unchanged_duplicate_needs_no_read_back() -> None:
    submission = RUNS[0].submissions[0]
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        evidence_client = ScenarioEvidenceApiClient(client, deadline_seconds=1.0)
        first = await evidence_client.submit(submission)
        second = await evidence_client.submit(submission)

    assert first.status == "accepted"
    assert second == SubmissionResult(
        SUBMISSION_DUPLICATE,
        {
            "saved_run_id": submission.run_id,
            "saved_event_id": submission.event_id,
        },
    )
    assert len(store.accepted) == 1


async def test_read_back_after_timeout_checks_the_report_id() -> None:
    class ClientThatLosesReplyAfterCommit(ScenarioEvidenceApiClient):
        def __init__(self, client: httpx.AsyncClient) -> None:
            super().__init__(client, deadline_seconds=1.0)
            self.bodies: list[bytes] = []

        async def _post(self, body: bytes) -> httpx.Response:
            self.bodies.append(body)
            response = await super()._post(body)
            if len(self.bodies) == 1:
                # The write reached the service but its response was lost to a timeout.
                raise TimeoutError
            return response

    submission = RUNS[0].submissions[0]
    store = InMemoryEvidenceStore()
    app = _ingestion_app(store)

    async with _client(app) as client:
        evidence_client = ClientThatLosesReplyAfterCommit(client)
        result = await evidence_client.submit(submission)

    assert result.status == "accepted"
    assert evidence_client.bodies == [evidence_client.bodies[0], evidence_client.bodies[0]]
    assert len(store.accepted) == 1


async def test_read_back_after_http_timeout_checks_saved_evidence() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise httpx.ReadTimeout("response deadline expired", request=request)
        return httpx.Response(
            201,
            json={"status": "accepted", "detail": {}},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result.status == "accepted"
    assert len(requests) == 2
    assert requests[0].content == requests[1].content


@pytest.mark.parametrize("error_type", [httpx.RemoteProtocolError, httpx.ReadError])
async def test_read_back_finds_evidence_after_connection_error(
    error_type: type[httpx.TransportError],
) -> None:
    class ClientThatLosesReplyAfterCommit(ScenarioEvidenceApiClient):
        def __init__(self, client: httpx.AsyncClient) -> None:
            super().__init__(client, deadline_seconds=1.0)
            self.attempts = 0

        async def _post(self, body: bytes) -> httpx.Response:
            self.attempts += 1
            response = await super()._post(body)
            if self.attempts == 1:
                raise error_type(
                    "response stream ended after commit", request=response.request
                )
            return response

    store = InMemoryEvidenceStore()
    submission = RUNS[0].submissions[0]
    async with _client(_ingestion_app(store)) as client:
        evidence_client = ClientThatLosesReplyAfterCommit(client)
        result = await evidence_client.submit(submission)

    assert result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert evidence_client.attempts == 2
    assert len(store.accepted) == 1


async def test_evidence_client_raises_unknown_outcome_after_two_httpx_timeouts() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("response deadline expired", request=request)

    submission = RUNS[0].submissions[0]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(EvidenceOutcomeUnknownError):
            await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(submission)

    assert attempts == 2


@pytest.mark.parametrize(
    "error_type",
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
        httpx.UnsupportedProtocol,
    ],
    ids=["connect-error", "connect-timeout", "pool-timeout", "unsupported-protocol"],
)
async def test_evidence_client_reports_known_pre_send_failure_after_retry(
    error_type: type[httpx.TransportError],
) -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise error_type("request was not sent", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(EvidencePreSendError):
            await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )

    assert attempts == 2


@pytest.mark.parametrize(
    ("deadline", "expected_backstop"),
    [(0.1, 0.35), (2.5, 2.75), (20.0, 22.0)],
)
def test_evidence_client_outer_backstop_is_wider_than_httpx_deadline(
    deadline: float, expected_backstop: float
) -> None:
    assert evidence_api_client._attempt_backstop_seconds(deadline) == pytest.approx(
        expected_backstop
    )


async def test_evidence_client_uses_attempt_deadline_for_httpx_timeout() -> None:
    seen_timeout: object | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_timeout
        seen_timeout = request.extensions.get("timeout")
        return httpx.Response(
            201,
            json={"status": "accepted", "detail": {}},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://test",
        timeout=0.01,
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=2.5).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert isinstance(seen_timeout, dict)
    assert seen_timeout == {
        "connect": 2.5,
        "read": 2.5,
        "write": 2.5,
        "pool": 2.5,
    }


async def test_unknown_api_outcome_fails_run_and_keeps_prior_outcomes() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                201, json={"status": "accepted", "detail": {}}, request=request
            )
        raise httpx.ReadTimeout("response deadline expired", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        record = await run_scenario(
            SCENARIO_ROOT,
            RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", "clean"),
            ScenarioEvidenceApiClient(client, deadline_seconds=1.0),
            ReplayConfig(CASE_START_TIME, "unpaced"),
            new_run_id=lambda: "api-unknown-outcome-run",
        )

    assert attempts == 3
    assert record.execution_status == REPLAY_FAILED
    assert record.failure_class == "ingestion_error"
    assert record.failure_details == {
        "event_id": "deliver_high_heat_reading",
        "sequence": 2,
        "error_type": "EvidenceOutcomeUnknownError",
    }
    assert [outcome.result.status for outcome in record.outcomes] == ["accepted"]


@pytest.mark.parametrize(
    "deadline",
    [0, -1, float("nan"), float("inf"), 10**400],
    ids=["zero", "negative", "nan", "infinite", "huge-integer"],
)
def test_evidence_client_rejects_invalid_numeric_deadlines(deadline: object) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        ScenarioEvidenceApiClient(None, deadline_seconds=deadline)  # type: ignore[arg-type]


@pytest.mark.parametrize("deadline", [True, "1"], ids=["boolean", "string"])
def test_evidence_client_rejects_invalid_deadline_types(deadline: object) -> None:
    with pytest.raises(TypeError, match="int or float"):
        ScenarioEvidenceApiClient(None, deadline_seconds=deadline)  # type: ignore[arg-type]


async def test_evidence_client_rejects_invalid_fields_before_sending_http() -> None:
    requests = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(500, request=request)

    submission = replace(
        RUNS[0].submissions[0], received_at="2026-10-15T09:00:00.000000Z"
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            submission
        )

    assert result.status == "rejected"
    assert requests == 0


async def test_evidence_client_matches_service_for_malformed_delivery() -> None:
    requests = 0
    submission = replace(RUNS[0].submissions[0], run_id="", sequence=-1)
    expected = await EvidenceIngestionService(InMemoryEvidenceStore()).submit(
        submission
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(500, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        actual = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            submission
        )

    assert actual == expected
    assert actual.status == "rejected"
    assert actual.detail["code"] == "INVALID_EVIDENCE_DELIVERY"
    assert requests == 0


@pytest.mark.parametrize(
    ("replacement_status", "replacement_content"),
    [
        (502, b"Bad Gateway"),
        (201, b'{"status":"accep'),
    ],
    ids=["server-error", "malformed-body"],
)
async def test_read_back_finds_evidence_after_unclear_reply(
    replacement_status: int, replacement_content: bytes
) -> None:
    store = InMemoryEvidenceStore()
    app_transport = httpx.ASGITransport(app=_ingestion_app(store))
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        response = await app_transport.handle_async_request(request)
        body = await response.aread()
        if attempts == 1:
            return httpx.Response(
                replacement_status,
                content=replacement_content,
                request=request,
            )
        return httpx.Response(
            response.status_code,
            content=body,
            headers=response.headers,
            request=request,
        )

    try:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test"
        ) as client:
            result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )
    finally:
        await app_transport.aclose()

    assert result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert attempts == 2
    assert len(store.accepted) == 1


async def test_evidence_client_raises_unknown_outcome_after_two_server_errors() -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            503,
            json={"error": "temporarily unavailable"},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(EvidenceOutcomeUnknownError):
            await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )

    assert attempts == 2


@pytest.mark.parametrize(
    ("status_code", "content"),
    [
        (201, b"not-json"),
        (201, b'{"status":"rejected","status":"accepted","detail":{}}'),
        (
            201,
            (
                b'{"status":"rejected","detail":{"code":"X",'
                b'"code":"EVIDENCE_ID_CONFLICT","saved_run_id":"run-1",'
                b'"saved_event_id":"deliver_original_report"}}'
            ),
        ),
        (201, b'{"status":"accepted","detail":{"value":NaN}}'),
        (
            422,
            (
                b'{"status":"rejected","detail":{"schema_id":"evidence_submission",'
                b'"violations":[{"code":"invalid","loc":[9007199254740992],'
                b'"message":"bad"}]}}'
            ),
        ),
    ],
    ids=[
        "not-json",
        "duplicate-status-key",
        "duplicate-detail-code-key",
        "non-json-detail",
        "unsafe-integer-location",
    ],
)
async def test_evidence_client_treats_undecodable_reply_as_unknown(
    status_code: int, content: bytes
) -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, content=content, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(EvidenceOutcomeUnknownError):
            await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )

    assert attempts == 2


@pytest.mark.parametrize(
    ("status_code", "content"),
    [
        (200, b"[]"),
        (200, b'{"status":"accepted"}'),
        (200, b'{"status":"unknown","detail":{}}'),
        (200, b'{"status":"accepted","detail":{}}'),
        (201, b'{"status":"accepted","detail":{"ignored":true}}'),
        (201, b'{"status":"accepted","detail":{},"ignored":true}'),
        (200, b'{"status":"duplicate","detail":{"saved_event_id":"deliver_original_report"}}'),
        (
            200,
            (
                b'{"status":"duplicate","detail":{"saved_run_id":"bad run",'
                b'"saved_event_id":"deliver_original_report"}}'
            ),
        ),
        (
            409,
            (
                b'{"status":"rejected","detail":{"code":"EVIDENCE_ID_CONFLICT",'
                b'"saved_event_id":"deliver_original_report"}}'
            ),
        ),
        (
            422,
            (
                b'{"status":"rejected","detail":{"schema_id":"evidence_submission",'
                b'"violations":[]}}'
            ),
        ),
        (
            422,
            (
                b'{"status":"rejected","detail":{"schema_id":"evidence_submission",'
                b'"violations":[{"code":"","loc":[],"message":"bad"}]}}'
            ),
        ),
        (
            422,
            b'{"status":"rejected","detail":{"code":"REQUEST_TOO_LARGE","message":"x"}}',
        ),
        (
            413,
            b'{"status":"rejected","detail":{"code":"INVALID_JSON","message":"x"}}',
        ),
        (
            422,
            b'{"status":"rejected","detail":{"code":"X","access_token":"secret"}}',
        ),
        (
            400,
            (
                b'{"status":"rejected","detail":{"code":"INVALID_JSON",'
                b'"message":"x","extra":"secret"}}'
            ),
        ),
        (
            422,
            (
                b'{"status":"rejected","detail":{"schema_id":"evidence_with_source",'
                b'"violations":[{"code":"bad","loc":["entity_refs",0],"message":"bad"}],'
                b'"truncated":false}}'
            ),
        ),
        (
            422,
            (
                b'{"status":"rejected","detail":{"schema_id":"evidence_with_source",'
                b'"violations":[{"code":"bad","loc":["entity_refs",0],"message":"bad"}],'
                b'"truncated":true}}'
            ),
        ),
    ],
    ids=[
        "not-object",
        "invalid-shape",
        "invalid-status",
        "wrong-code",
        "accepted-detail",
        "response-extra-field",
        "duplicate-missing-run",
        "duplicate-invalid-run",
        "conflict-missing-run",
        "empty-violations",
        "invalid-violation",
        "too-large-wrong-status",
        "invalid-json-wrong-status",
        "unknown-rejection-code",
        "coded-rejection-extra-field",
        "validation-truncated-false",
        "validation-truncated-short-list",
    ],
)
async def test_evidence_client_rejects_invalid_endpoint_responses(
    status_code: int, content: bytes
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, content=content, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        evidence_client = ScenarioEvidenceApiClient(client, deadline_seconds=1.0)
        with pytest.raises(EvidenceApiProtocolError):
            await evidence_client.submit(RUNS[0].submissions[0])


@pytest.mark.parametrize(
    "loc",
    [
        pytest.param([{"unexpected": True}], id="object"),
        pytest.param([True], id="boolean"),
        pytest.param([1.5], id="float"),
        pytest.param([["nested"]], id="nested-list"),
        pytest.param([None], id="null"),
    ],
)
async def test_evidence_client_rejects_invalid_violation_locations(
    loc: list[object],
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "status": "rejected",
                "detail": {
                    "schema_id": "evidence_submission",
                    "violations": [{"code": "invalid", "loc": loc, "message": "bad"}],
                },
            },
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        with pytest.raises(EvidenceApiProtocolError):
            await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
                RUNS[0].submissions[0]
            )


async def test_evidence_client_accepts_a_well_formed_conflict_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "status": "rejected",
                "detail": {
                    "code": "EVIDENCE_ID_CONFLICT",
                    "saved_run_id": "run-original",
                    "saved_event_id": "deliver_original_report",
                },
            },
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(
        SUBMISSION_REJECTED,
        {
            "code": "EVIDENCE_ID_CONFLICT",
            "saved_run_id": "run-original",
            "saved_event_id": "deliver_original_report",
        },
    )


async def test_evidence_client_accepts_structured_bad_request_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "status": "rejected",
                "detail": {"code": INVALID_JSON, "message": "malformed request"},
            },
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(
        SUBMISSION_REJECTED, {"code": INVALID_JSON, "message": "malformed request"}
    )


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        (
            413,
            {"code": "REQUEST_TOO_LARGE", "message": "request body exceeds limit"},
        ),
        (
            422,
            {"code": "UNKNOWN_SCHEMA_ID", "schema_id": "unknown_record"},
        ),
    ],
    ids=["request-too-large", "envelope-validation"],
)
async def test_evidence_client_accepts_known_coded_rejections(
    status_code: int, detail: dict[str, object]
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"status": "rejected", "detail": detail},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(SUBMISSION_REJECTED, detail)


@pytest.mark.parametrize("truncated", [False, True], ids=["complete", "truncated"])
async def test_evidence_client_accepts_structured_validation_response(
    truncated: bool,
) -> None:
    violation_count = MAX_EVIDENCE_RESPONSE_VIOLATIONS if truncated else 1
    detail: dict[str, object] = {
        "schema_id": "evidence_submission",
        "violations": [
            {"code": "missing", "loc": ["delivery", index], "message": "required"}
            for index in range(violation_count)
        ],
    }
    if truncated:
        detail["truncated"] = True

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={"status": "rejected", "detail": detail},
            request=request,
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        result = await ScenarioEvidenceApiClient(client, deadline_seconds=1.0).submit(
            RUNS[0].submissions[0]
        )

    assert result == SubmissionResult(SUBMISSION_REJECTED, detail)


def _document(submission: EvidenceSubmission) -> dict[str, object]:
    return evidence_submission_document(
        record_from_submission(submission),
        EvidenceDelivery.from_submission(submission),
    )


def _seen_before(run: EvidenceDeliveryCase, index: int) -> bool:
    evidence_id = run.submissions[index].evidence_input.evidence_id
    return any(item.evidence_input.evidence_id == evidence_id for item in run.submissions[:index])


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _ingestion_app(store: InMemoryEvidenceStore) -> FastAPI:
    return create_app(
        EvidenceIngestionService(store).ingest, enable_scenario_ingestion=True
    )
