"""DATA-02 idempotency and validation tests at canonical ingestion."""

import asyncio
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime
from threading import Event, get_ident

import pytest
from evidence_fixtures import (
    SCENARIO_ROOT,
    EvidenceFixtureRun,
    array_evidence_submission,
    evidence_fixture_runs,
    evidence_v2_document,
    repeated_run_submissions,
)
from pydantic import JsonValue

from incident_platform.evidence.loader import (
    dump_evidence,
    parse_evidence,
)
from incident_platform.evidence.model import AnyEvidenceRecord, EvidenceRecord, EvidenceRecordV2
from incident_platform.ingestion import service as ingestion_service
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceIngestionService,
    EvidenceRegistration,
    EvidenceStoreProtocolError,
    InMemoryEvidenceCanonicalStore,
    record_from_submission,
)
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import (
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
    build_submissions,
    replay,
)

RUNS = evidence_fixture_runs()
SERVICE_RUNS = tuple(
    run for run in RUNS if run.condition in {"clean", "delayed"}
)


@pytest.mark.parametrize(
    "run",
    SERVICE_RUNS,
    ids=lambda run: f"{run.scenario_id}-{run.condition}",
)
async def test_service_preserves_valid_scenario_evidence(
    run: EvidenceFixtureRun,
) -> None:
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    results = [await service.submit(submission) for submission in run.submissions]

    assert results == [SubmissionResult("accepted", {}) for _ in run.submissions]
    assert len(store.accepted) == len(run.submissions)
    for submission, accepted in zip(run.submissions, store.accepted, strict=True):
        _assert_lossless_delivery(submission, accepted)


async def test_invalid_delivery_returns_structured_error_without_storage() -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    invalid = replace(submission, received_at="2026-10-15T09:00:00.000000Z")
    store = InMemoryEvidenceCanonicalStore()

    result = await EvidenceIngestionService(store).submit(invalid)

    assert result.status == "rejected"
    assert result.detail["schema_id"] == "evidence_record"
    assert [violation["code"] for violation in result.detail["violations"]] == [
        "OBSERVED_AFTER_RECEIVED"
    ]
    assert store.accepted == ()


def test_scenario_arrays_are_projected_as_wire_arrays() -> None:
    record = record_from_submission(array_evidence_submission())
    exported = dump_evidence(record)
    assert isinstance(exported["payload"]["samples"], list)
    assert isinstance(exported["quality"]["checks"], list)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run_id", ""),
        ("scenario_id", "bad id"),
        ("scenario_version", None),
        ("event_id", "event/1"),
        ("sequence", 0),
        ("sequence", True),
        ("sequence", 2**53),
    ],
)
async def test_canonical_ingestion_revalidates_delivery_before_forwarding(
    field: str, value: object
) -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    delivery = EvidenceDelivery.from_submission(submission).model_copy(update={field: value})
    store = InMemoryEvidenceCanonicalStore()

    result = await EvidenceIngestionService(store).ingest(
        record_from_submission(submission), delivery
    )

    assert result.status == "rejected"
    assert result.detail["code"] == "INVALID_EVIDENCE_DELIVERY"
    assert result.detail["violations"][0]["loc"] == [field]
    assert store.accepted == ()


async def test_submit_rejects_invalid_delivery_before_forwarding() -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    invalid = replace(submission, run_id="bad run id")
    store = InMemoryEvidenceCanonicalStore()

    result = await EvidenceIngestionService(store).submit(invalid)

    assert result.status == "rejected"
    assert result.detail["code"] == "INVALID_EVIDENCE_DELIVERY"
    assert result.detail["violations"][0]["loc"] == ["run_id"]
    assert store.accepted == ()


@pytest.mark.parametrize(
    ("schema_version", "record_type"),
    [("1.0.0", EvidenceRecord), ("2.0.0", EvidenceRecordV2)],
)
async def test_canonical_ingestion_accepts_each_supported_record_version(
    schema_version: str,
    record_type: type[EvidenceRecord] | type[EvidenceRecordV2],
) -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    v2_document = dump_evidence(record_from_submission(submission))
    if schema_version == "1.0.0":
        document = {
            key: value
            for key, value in v2_document.items()
            if key
            not in {"raw_ref", "provenance", "quality", "derived_from_evidence_ids"}
        }
        document["schema_version"] = schema_version
    else:
        document = v2_document
    record = parse_evidence(document)
    delivery = EvidenceDelivery(
        run_id="direct-ingestion-test",
        scenario_id=submission.scenario_id,
        scenario_version=submission.scenario_version,
        event_id=submission.event_id,
        sequence=submission.sequence,
    )
    store = InMemoryEvidenceCanonicalStore()

    result = await EvidenceIngestionService(store).ingest(record, delivery)

    assert result == SubmissionResult("accepted", {})
    assert len(store.accepted) == 1
    assert isinstance(store.accepted[0].record, record_type)
    assert store.accepted[0].record == record
    assert store.accepted[0].delivery == delivery
    assert asdict(store.accepted[0]) == {
        "record": record,
        "delivery": delivery,
    }


async def test_canonical_ingestion_revalidates_unsafe_model_copies() -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    record = record_from_submission(submission).model_copy(
        update={"received_at": "2026-10-15T09:00:00.000000Z"}
    )
    delivery = EvidenceDelivery.from_submission(submission)
    store = InMemoryEvidenceCanonicalStore()

    result = await EvidenceIngestionService(store).ingest(record, delivery)

    assert result.status == "rejected"
    assert [violation["code"] for violation in result.detail["violations"]] == [
        "OBSERVED_AFTER_RECEIVED"
    ]
    assert store.accepted == ()


async def test_duplicate_keeps_first_delivery_when_reception_is_later() -> None:
    original = _run("fire-smoke-room-01", "clean").submissions[0]
    delayed = replace(
        original,
        event_id="evt-redelivery",
        sequence=original.sequence + 1,
        received_at="2026-10-15T11:00:00.000000Z",
    )
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    first = await service.submit(original)
    second = await service.submit(delayed)

    assert first == SubmissionResult("accepted", {})
    assert second == SubmissionResult(
        "duplicate",
        {
            "canonical_run_id": original.run_id,
            "canonical_event_id": original.event_id,
        },
    )
    assert len(store.accepted) == 1
    assert store.accepted[0].record.received_at == original.received_at


async def test_conflicting_content_for_same_evidence_id_is_rejected() -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    original = parse_evidence(_document_for(submission))
    conflicting_document = _document_for(submission)
    conflicting_document["payload"] = {"alarm": "cleared"}
    conflicting = parse_evidence(conflicting_document)
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(original, EvidenceDelivery.from_submission(submission))
    second = await service.ingest(
        conflicting,
        EvidenceDelivery.from_submission(submission).model_copy(
            update={"event_id": "evt-conflict", "sequence": submission.sequence + 1}
        ),
    )

    assert first == SubmissionResult("accepted", {})
    assert second == SubmissionResult(
        "rejected",
        {
            "code": "EVIDENCE_ID_CONFLICT",
            "canonical_run_id": submission.run_id,
            "canonical_event_id": submission.event_id,
        },
    )
    assert len(store.accepted) == 1


async def test_v1_and_v2_with_same_evidence_id_conflict() -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    v2_document = _document_for(submission)
    v1_document = {
        key: value
        for key, value in v2_document.items()
        if key not in {"raw_ref", "provenance", "quality", "derived_from_evidence_ids"}
    }
    v1_document["schema_version"] = "1.0.0"
    delivery = EvidenceDelivery.from_submission(submission)
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(parse_evidence(v1_document), delivery)
    second = await service.ingest(parse_evidence(v2_document), delivery)

    assert first == SubmissionResult("accepted", {})
    assert second.status == "rejected"
    assert second.detail["code"] == "EVIDENCE_ID_CONFLICT"


async def test_identity_uses_set_refs_object_order_and_json_number_equality() -> None:
    submission = _run("equipment-ahu-fan-fault-01", "clean").submissions[0]
    first_document = _document_for(submission)
    first_document["entity_refs"] = ["ahu-01", "floor-01"]
    first_document["payload"] = {"nested": {"reading": 1, "active": True}}
    second_document = deepcopy(first_document)
    second_document["entity_refs"] = ["floor-01", "ahu-01"]
    second_document["payload"] = {"nested": {"active": True, "reading": 1.0}}
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(
        parse_evidence(first_document), EvidenceDelivery.from_submission(submission)
    )
    second = await service.ingest(
        parse_evidence(second_document),
        EvidenceDelivery.from_submission(submission).model_copy(
            update={"event_id": "evt-equivalent"}
        ),
    )

    assert first.status == "accepted"
    assert second == SubmissionResult(
        "duplicate",
        {
            "canonical_run_id": submission.run_id,
            "canonical_event_id": submission.event_id,
        },
    )


async def test_boolean_and_number_are_distinct_identity_values() -> None:
    submission = _run("equipment-ahu-fan-fault-01", "clean").submissions[0]
    boolean_document = _document_for(submission)
    boolean_document["payload"] = {"value": True}
    number_document = deepcopy(boolean_document)
    number_document["payload"] = {"value": 1}
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    await service.ingest(
        parse_evidence(boolean_document), EvidenceDelivery.from_submission(submission)
    )
    result = await service.ingest(
        parse_evidence(number_document), EvidenceDelivery.from_submission(submission)
    )

    assert result.status == "rejected"
    assert result.detail["code"] == "EVIDENCE_ID_CONFLICT"


async def test_concurrent_redeliveries_are_registered_once() -> None:
    submission = _run("equipment-ahu-fan-fault-01", "clean").submissions[0]
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    results = await asyncio.gather(*(service.submit(submission) for _ in range(12)))

    assert results.count(SubmissionResult("accepted", {})) == 1
    assert all(result.status in {"accepted", "duplicate"} for result in results)
    assert len(store.accepted) == 1


async def test_concurrent_conflicts_use_first_registered_after_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = _run("equipment-ahu-fan-fault-01", "clean").submissions[0]
    slow_document = _document_for(submission)
    slow_document["payload"] = {"candidate": "slow"}
    fast_document = _document_for(submission)
    fast_document["payload"] = {"candidate": "fast"}
    slow_record = parse_evidence(slow_document)
    fast_record = parse_evidence(fast_document)
    slow_delivery = EvidenceDelivery.from_submission(submission)
    fast_delivery = slow_delivery.model_copy(
        update={"event_id": "evt-fast-register", "sequence": submission.sequence + 1}
    )

    slow_validation_started = Event()
    release_slow_validation = Event()
    original_validate = ingestion_service.validated_evidence_identity

    def controlled_validation(
        record: AnyEvidenceRecord,
    ) -> tuple[AnyEvidenceRecord, str]:
        if record is slow_record:
            slow_validation_started.set()
            assert release_slow_validation.wait(timeout=2)
        return original_validate(record)

    monkeypatch.setattr(ingestion_service, "validated_evidence_identity", controlled_validation)
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    slow_task = asyncio.create_task(service.ingest(slow_record, slow_delivery))
    assert await asyncio.to_thread(slow_validation_started.wait, 2)
    fast_result = await service.ingest(fast_record, fast_delivery)
    release_slow_validation.set()
    slow_result = await slow_task

    assert fast_result == SubmissionResult("accepted", {})
    assert slow_result == SubmissionResult(
        "rejected",
        {
            "code": "EVIDENCE_ID_CONFLICT",
            "canonical_run_id": submission.run_id,
            "canonical_event_id": fast_delivery.event_id,
        },
    )
    assert len(store.accepted) == 1
    assert store.accepted[0].record == fast_record
    assert store.accepted[0].delivery == fast_delivery


async def test_shared_service_isolates_independent_runs_of_the_same_scenario() -> None:
    first_run, second_run = repeated_run_submissions()
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    first_results = [await service.submit(item) for item in first_run]
    second_results = [await service.submit(item) for item in second_run]

    assert all(result.status == "accepted" for result in first_results + second_results)
    assert len(store.accepted) == len(first_run) + len(second_run)
    assert {item.delivery.run_id for item in store.accepted} == {
        "fixture-repeat-a",
        "fixture-repeat-b",
    }


async def test_shared_service_isolates_runs_with_different_origins() -> None:
    fixture_run = _run("fire-smoke-room-01", "clean")
    loaded = load_scenario_run(SCENARIO_ROOT, fixture_run.scenario_id, "r1", "clean")
    early = build_submissions(
        loaded, ReplayConfig(datetime(2026, 10, 15, tzinfo=UTC), "unpaced"), "run-early"
    )
    late = build_submissions(
        loaded, ReplayConfig(datetime(2026, 10, 16, tzinfo=UTC), "unpaced"), "run-late"
    )
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    results = [await service.submit(item) for item in (*early, *late)]

    assert all(result.status == "accepted" for result in results)
    assert len(store.accepted) == len(early) + len(late)


async def test_concurrent_independent_runs_do_not_claim_each_others_evidence() -> None:
    first_run, second_run = repeated_run_submissions()
    store = InMemoryEvidenceCanonicalStore()
    service = EvidenceIngestionService(store)

    results = await asyncio.gather(
        service.submit(first_run[0]), service.submit(second_run[0])
    )

    assert results == [SubmissionResult("accepted", {}), SubmissionResult("accepted", {})]
    assert len(store.accepted) == 2


async def test_unknown_store_status_fails_closed() -> None:
    class InvalidStatusStore:
        async def register(
            self, accepted: AcceptedEvidence, identity: str
        ) -> EvidenceRegistration:
            return EvidenceRegistration("unexpected", accepted)  # type: ignore[arg-type]

    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    with pytest.raises(EvidenceStoreProtocolError, match="unsupported status"):
        await EvidenceIngestionService(InvalidStatusStore()).submit(submission)


async def test_ingestion_serializes_each_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = _run("fire-smoke-room-01", "clean").submissions[0]
    calls = 0
    original = ingestion_service.dump_evidence

    def counting_dump(record: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return original(record)  # type: ignore[arg-type, return-value]

    monkeypatch.setattr(ingestion_service, "dump_evidence", counting_dump)
    result = await EvidenceIngestionService(InMemoryEvidenceCanonicalStore()).submit(submission)
    assert result.status == "accepted"
    assert calls == 1


async def test_identity_projection_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = get_ident()
    projection_thread: int | None = None
    original = ingestion_service._identity_projection

    def recording_projection(document: dict[str, JsonValue]) -> str:
        nonlocal projection_thread
        projection_thread = get_ident()
        return original(document)

    monkeypatch.setattr(ingestion_service, "_identity_projection", recording_projection)
    result = await EvidenceIngestionService(InMemoryEvidenceCanonicalStore()).submit(
        _run("fire-smoke-room-01", "clean").submissions[0]
    )

    assert result.status == "accepted"
    assert projection_thread is not None and projection_thread != event_loop_thread


async def test_service_is_callable_by_the_scenario_scheduler() -> None:
    fixture_run = _run("equipment-ahu-fan-fault-01", "clean")
    loaded = load_scenario_run(
        SCENARIO_ROOT,
        fixture_run.scenario_id,
        "r1",
        fixture_run.condition,
    )
    store = InMemoryEvidenceCanonicalStore()

    result = await replay(
        loaded,
        EvidenceIngestionService(store),
        ReplayConfig(datetime(2026, 10, 15, 10, 0, tzinfo=UTC), "unpaced"),
        run_id="ingestion-service-test",
    )

    assert result.status == "completed"
    assert [outcome.result for outcome in result.outcomes] == [
        SubmissionResult("accepted", {}) for _ in loaded.events
    ]
    assert len(store.accepted) == len(loaded.events)


def _run(scenario_id: str, condition: str) -> EvidenceFixtureRun:
    return next(
        run for run in RUNS if run.scenario_id == scenario_id and run.condition == condition
    )


def _document_for(submission: EvidenceSubmission) -> dict[str, object]:
    return deepcopy(evidence_v2_document(submission))


def _assert_lossless_delivery(submission: EvidenceSubmission, accepted: AcceptedEvidence) -> None:
    record = accepted.record
    evidence = submission.evidence_input
    assert record.evidence_id == evidence.evidence_id
    assert record.source_id == evidence.source_id
    assert record.modality == evidence.modality
    assert record.payload.to_dict() == evidence.payload
    assert record.entity_refs == evidence.entity_refs
    assert record.observed_at == submission.observed_at
    assert record.received_at == submission.received_at
    assert record.raw_ref == evidence.raw_ref
    assert tuple(step.model_dump(mode="json") for step in record.provenance) == tuple(
        step.model_dump(mode="json") for step in evidence.provenance
    )
    if evidence.quality is None:
        assert record.quality is None
    else:
        assert record.quality is not None
        assert record.quality.to_dict() == evidence.quality
    assert record.derived_from_evidence_ids == ()
    assert accepted.delivery.run_id == submission.run_id
    assert accepted.delivery.scenario_id == submission.scenario_id
    assert accepted.delivery.scenario_version == submission.scenario_version
    assert accepted.delivery.event_id == submission.event_id
    assert accepted.delivery.sequence == submission.sequence
