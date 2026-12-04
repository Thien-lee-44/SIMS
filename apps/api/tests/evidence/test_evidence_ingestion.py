"""Check evidence at intake and save repeated reports once."""

import asyncio
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime
from threading import Event, get_ident

import pytest
from pydantic import JsonValue
from scenario_evidence_test_data import (
    SCENARIO_ROOT,
    EvidenceDeliveryCase,
    array_evidence_submission,
    evidence_delivery_cases,
    evidence_document_with_source,
    repeated_run_submissions,
)

from incident_platform.contracts.errors import EVIDENCE_ID_CONFLICT
from incident_platform.evidence.loader import (
    dump_evidence,
    parse_evidence,
)
from incident_platform.evidence.model import (
    AnyEvidenceRecord,
    EvidenceKind,
    EvidenceRecord,
    EvidenceWithSource,
)
from incident_platform.ingestion import service as ingestion_service
from incident_platform.ingestion.service import (
    AcceptedEvidence,
    EvidenceDelivery,
    EvidenceIngestionService,
    EvidenceRegistration,
    EvidenceStoreProtocolError,
    InMemoryEvidenceStore,
    record_from_submission,
)
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import (
    REPLAY_COMPLETED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    ReplayConfig,
    SubmissionResult,
    build_submissions,
    replay,
)

RUNS = evidence_delivery_cases()
SERVICE_RUNS = tuple(
    run for run in RUNS if run.condition in {BASE_REPORTS, "delayed"}
)


@pytest.mark.parametrize(
    "run",
    SERVICE_RUNS,
    ids=lambda run: f"{run.scenario_id}-{run.condition}",
)
async def test_service_keeps_valid_scenario_evidence(
    run: EvidenceDeliveryCase,
) -> None:
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    results = [await service.submit(submission) for submission in run.submissions]

    assert results == [SubmissionResult(SUBMISSION_ACCEPTED, {}) for _ in run.submissions]
    assert len(store.accepted) == len(run.submissions)
    for submission, accepted in zip(run.submissions, store.accepted, strict=True):
        _assert_lossless_delivery(submission, accepted)


async def test_invalid_delivery_returns_structured_error_without_storage() -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    invalid = replace(submission, received_at="2026-10-15T09:00:00.000000Z")
    store = InMemoryEvidenceStore()

    result = await EvidenceIngestionService(store).submit(invalid)

    assert result.status == "rejected"
    assert result.detail["schema_id"] == "evidence_with_source"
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
        ("scenario_input_id", None),
        ("event_id", "event/1"),
        ("sequence", 0),
        ("sequence", True),
        ("sequence", 2**53),
    ],
)
async def test_evidence_ingestion_rejects_invalid_delivery_before_saving_it(
    field: str, value: object
) -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    delivery = EvidenceDelivery.from_submission(submission).model_copy(update={field: value})
    store = InMemoryEvidenceStore()

    result = await EvidenceIngestionService(store).ingest(
        record_from_submission(submission), delivery
    )

    assert result.status == "rejected"
    assert result.detail["code"] == "INVALID_EVIDENCE_DELIVERY"
    assert result.detail["violations"][0]["loc"] == [field]
    assert store.accepted == ()


async def test_submit_rejects_invalid_delivery_before_forwarding() -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    invalid = replace(submission, run_id="bad run id")
    store = InMemoryEvidenceStore()

    result = await EvidenceIngestionService(store).submit(invalid)

    assert result.status == "rejected"
    assert result.detail["code"] == "INVALID_EVIDENCE_DELIVERY"
    assert result.detail["violations"][0]["loc"] == ["run_id"]
    assert store.accepted == ()


@pytest.mark.parametrize(
    ("kind", "record_type"),
    [(EvidenceKind.RECORD, EvidenceRecord), (EvidenceKind.WITH_SOURCE, EvidenceWithSource)],
)
async def test_evidence_ingestion_accepts_each_record_kind(
    kind: EvidenceKind,
    record_type: type[EvidenceRecord] | type[EvidenceWithSource],
) -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    later_record = dump_evidence(record_from_submission(submission))
    if kind is EvidenceKind.RECORD:
        document = {
            key: value
            for key, value in later_record.items()
            if key
            not in {"raw_ref", "processing_steps", "quality", "parent_evidence_ids"}
        }
        document["schema_id"] = kind
    else:
        document = later_record
    record = parse_evidence(document)
    delivery = EvidenceDelivery(
        run_id="direct-ingestion-test",
        scenario_id=submission.scenario_id,
        scenario_input_id=submission.scenario_input_id,
        event_id=submission.event_id,
        sequence=submission.sequence,
    )
    store = InMemoryEvidenceStore()

    result = await EvidenceIngestionService(store).ingest(record, delivery)

    assert result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert len(store.accepted) == 1
    assert isinstance(store.accepted[0].record, record_type)
    assert store.accepted[0].record == record
    assert store.accepted[0].delivery == delivery
    assert asdict(store.accepted[0]) == {
        "record": record,
        "delivery": delivery,
    }


async def test_evidence_ingestion_rechecks_changed_models_before_saving_them() -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    record = record_from_submission(submission).model_copy(
        update={"received_at": "2026-10-15T09:00:00.000000Z"}
    )
    delivery = EvidenceDelivery.from_submission(submission)
    store = InMemoryEvidenceStore()

    result = await EvidenceIngestionService(store).ingest(record, delivery)

    assert result.status == "rejected"
    assert [violation["code"] for violation in result.detail["violations"]] == [
        "OBSERVED_AFTER_RECEIVED"
    ]
    assert store.accepted == ()


async def test_duplicate_keeps_first_delivery_when_reception_is_later() -> None:
    original = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    delayed = replace(
        original,
        event_id="deliver_smoke_alarm_again",
        sequence=original.sequence + 1,
        received_at="2026-10-15T11:00:00.000000Z",
    )
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    first = await service.submit(original)
    second = await service.submit(delayed)

    assert first == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert second == SubmissionResult(
        SUBMISSION_DUPLICATE,
        {
            "saved_run_id": original.run_id,
            "saved_event_id": original.event_id,
        },
    )
    assert len(store.accepted) == 1
    assert store.accepted[0].record.received_at == original.received_at


async def test_conflicting_content_for_same_evidence_id_is_rejected() -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    original = parse_evidence(_document_for(submission))
    conflicting_document = _document_for(submission)
    conflicting_document["payload"] = {"alarm": "cleared"}
    conflicting = parse_evidence(conflicting_document)
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(original, EvidenceDelivery.from_submission(submission))
    second = await service.ingest(
        conflicting,
        EvidenceDelivery.from_submission(submission).model_copy(
            update={"event_id": "deliver_conflicting_alarm_state", "sequence": submission.sequence + 1}
        ),
    )

    assert first == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert second == SubmissionResult(
        SUBMISSION_REJECTED,
        {
            "code": EVIDENCE_ID_CONFLICT,
            "saved_run_id": submission.run_id,
            "saved_event_id": submission.event_id,
        },
    )
    assert len(store.accepted) == 1


async def test_two_formats_with_the_same_evidence_id_conflict() -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    later_record = _document_for(submission)
    earlier_record = {
        key: value
        for key, value in later_record.items()
        if key not in {"raw_ref", "processing_steps", "quality", "parent_evidence_ids"}
    }
    earlier_record["schema_id"] = EvidenceKind.RECORD
    delivery = EvidenceDelivery.from_submission(submission)
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(parse_evidence(earlier_record), delivery)
    second = await service.ingest(parse_evidence(later_record), delivery)

    assert first == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert second.status == "rejected"
    assert second.detail["code"] == EVIDENCE_ID_CONFLICT


async def test_identity_uses_set_refs_object_order_and_json_number_equality() -> None:
    submission = _run(AIR_HANDLER_FAN_FAULT, "clean").submissions[0]
    first_document = _document_for(submission)
    first_document["entity_refs"] = ["ahu-01", "floor-01"]
    first_document["payload"] = {"nested": {"reading": 1, "active": True}}
    second_document = deepcopy(first_document)
    second_document["entity_refs"] = ["floor-01", "ahu-01"]
    second_document["payload"] = {"nested": {"active": True, "reading": 1.0}}
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    first = await service.ingest(
        parse_evidence(first_document), EvidenceDelivery.from_submission(submission)
    )
    second = await service.ingest(
        parse_evidence(second_document),
        EvidenceDelivery.from_submission(submission).model_copy(
            update={"event_id": "deliver_equivalent_report"}
        ),
    )

    assert first.status == "accepted"
    assert second == SubmissionResult(
        SUBMISSION_DUPLICATE,
        {
            "saved_run_id": submission.run_id,
            "saved_event_id": submission.event_id,
        },
    )


async def test_boolean_and_number_are_distinct_identity_values() -> None:
    submission = _run(AIR_HANDLER_FAN_FAULT, "clean").submissions[0]
    boolean_document = _document_for(submission)
    boolean_document["payload"] = {"value": True}
    number_document = deepcopy(boolean_document)
    number_document["payload"] = {"value": 1}
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    await service.ingest(
        parse_evidence(boolean_document), EvidenceDelivery.from_submission(submission)
    )
    result = await service.ingest(
        parse_evidence(number_document), EvidenceDelivery.from_submission(submission)
    )

    assert result.status == "rejected"
    assert result.detail["code"] == EVIDENCE_ID_CONFLICT


async def test_concurrent_redeliveries_are_registered_once() -> None:
    submission = _run(AIR_HANDLER_FAN_FAULT, "clean").submissions[0]
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    results = await asyncio.gather(*(service.submit(submission) for _ in range(12)))

    assert results.count(SubmissionResult(SUBMISSION_ACCEPTED, {})) == 1
    assert all(result.status in {"accepted", "duplicate"} for result in results)
    assert len(store.accepted) == 1


async def test_concurrent_conflicts_use_first_registered_after_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = _run(AIR_HANDLER_FAN_FAULT, "clean").submissions[0]
    slow_document = _document_for(submission)
    slow_document["payload"] = {"candidate": "slow"}
    fast_document = _document_for(submission)
    fast_document["payload"] = {"candidate": "fast"}
    slow_record = parse_evidence(slow_document)
    fast_record = parse_evidence(fast_document)
    slow_delivery = EvidenceDelivery.from_submission(submission)
    fast_delivery = slow_delivery.model_copy(
        update={"event_id": "deliver_report_that_finishes_first", "sequence": submission.sequence + 1}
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
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    slow_task = asyncio.create_task(service.ingest(slow_record, slow_delivery))
    assert await asyncio.to_thread(slow_validation_started.wait, 2)
    fast_result = await service.ingest(fast_record, fast_delivery)
    release_slow_validation.set()
    slow_result = await slow_task

    assert fast_result == SubmissionResult(SUBMISSION_ACCEPTED, {})
    assert slow_result == SubmissionResult(
        SUBMISSION_REJECTED,
        {
            "code": EVIDENCE_ID_CONFLICT,
            "saved_run_id": submission.run_id,
            "saved_event_id": fast_delivery.event_id,
        },
    )
    assert len(store.accepted) == 1
    assert store.accepted[0].record == fast_record
    assert store.accepted[0].delivery == fast_delivery


async def test_one_service_keeps_runs_of_the_same_scenario_separate() -> None:
    first_run, second_run = repeated_run_submissions()
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    first_results = [await service.submit(item) for item in first_run]
    second_results = [await service.submit(item) for item in second_run]

    assert all(result.status == "accepted" for result in first_results + second_results)
    assert len(store.accepted) == len(first_run) + len(second_run)
    assert {item.delivery.run_id for item in store.accepted} == {
        "original-case-run",
        "repeated-case-run",
    }


async def test_one_service_keeps_runs_with_different_start_times_separate() -> None:
    sample_run = _run(SMOKE_IN_ROOM, "clean")
    loaded = load_scenario_run(SCENARIO_ROOT, sample_run.scenario_id, "sensor_and_staff_reports", BASE_REPORTS)
    early = build_submissions(
        loaded, ReplayConfig(datetime(2026, 10, 15, tzinfo=UTC), "unpaced"), "run-early"
    )
    late = build_submissions(
        loaded, ReplayConfig(datetime(2026, 10, 16, tzinfo=UTC), "unpaced"), "run-late"
    )
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    results = [await service.submit(item) for item in (*early, *late)]

    assert all(result.status == "accepted" for result in results)
    assert len(store.accepted) == len(early) + len(late)


async def test_concurrent_independent_runs_do_not_claim_each_others_evidence() -> None:
    first_run, second_run = repeated_run_submissions()
    store = InMemoryEvidenceStore()
    service = EvidenceIngestionService(store)

    results = await asyncio.gather(
        service.submit(first_run[0]), service.submit(second_run[0])
    )

    assert results == [SubmissionResult(SUBMISSION_ACCEPTED, {}), SubmissionResult(SUBMISSION_ACCEPTED, {})]
    assert len(store.accepted) == 2


async def test_unknown_store_status_fails_closed() -> None:
    class InvalidStatusStore:
        async def register(
            self, accepted: AcceptedEvidence, identity: str
        ) -> EvidenceRegistration:
            return EvidenceRegistration("unexpected", accepted)  # type: ignore[arg-type]

    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    with pytest.raises(EvidenceStoreProtocolError, match="unknown status"):
        await EvidenceIngestionService(InvalidStatusStore()).submit(submission)


async def test_ingestion_serializes_each_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submission = _run(SMOKE_IN_ROOM, "clean").submissions[0]
    calls = 0
    original = ingestion_service.dump_evidence

    def counting_dump(record: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return original(record)  # type: ignore[arg-type, return-value]

    monkeypatch.setattr(ingestion_service, "dump_evidence", counting_dump)
    result = await EvidenceIngestionService(InMemoryEvidenceStore()).submit(submission)
    assert result.status == "accepted"
    assert calls == 1


async def test_evidence_identity_check_runs_outside_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = get_ident()
    identity_thread: int | None = None
    original = ingestion_service._evidence_identity_fields

    def record_identity_thread(document: dict[str, JsonValue]) -> str:
        nonlocal identity_thread
        identity_thread = get_ident()
        return original(document)

    monkeypatch.setattr(ingestion_service, "_evidence_identity_fields", record_identity_thread)
    result = await EvidenceIngestionService(InMemoryEvidenceStore()).submit(
        _run(SMOKE_IN_ROOM, "clean").submissions[0]
    )

    assert result.status == "accepted"
    assert identity_thread is not None and identity_thread != event_loop_thread


async def test_service_is_callable_by_the_scenario_scheduler() -> None:
    sample_run = _run(AIR_HANDLER_FAN_FAULT, "clean")
    loaded = load_scenario_run(
        SCENARIO_ROOT,
        sample_run.scenario_id,
        "sensor_and_staff_reports",
        sample_run.condition,
    )
    store = InMemoryEvidenceStore()

    result = await replay(
        loaded,
        EvidenceIngestionService(store),
        ReplayConfig(datetime(2026, 10, 15, 10, 0, tzinfo=UTC), "unpaced"),
        run_id="ingestion-service-test",
    )

    assert result.status == REPLAY_COMPLETED
    assert [outcome.result for outcome in result.outcomes] == [
        SubmissionResult(SUBMISSION_ACCEPTED, {}) for _ in loaded.events
    ]
    assert len(store.accepted) == len(loaded.events)


def _run(scenario_id: str, condition: str) -> EvidenceDeliveryCase:
    return next(
        run for run in RUNS if run.scenario_id == scenario_id and run.condition == condition
    )


def _document_for(submission: EvidenceSubmission) -> dict[str, object]:
    return deepcopy(evidence_document_with_source(submission))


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
    assert tuple(step.model_dump(mode="json") for step in record.processing_steps) == tuple(
        step.model_dump(mode="json") for step in evidence.processing_steps
    )
    if evidence.quality is None:
        assert record.quality is None
    else:
        assert record.quality is not None
        assert record.quality.to_dict() == evidence.quality
    assert record.parent_evidence_ids == ()
    assert accepted.delivery.run_id == submission.run_id
    assert accepted.delivery.scenario_id == submission.scenario_id
    assert accepted.delivery.scenario_input_id == submission.scenario_input_id
    assert accepted.delivery.event_id == submission.event_id
    assert accepted.delivery.sequence == submission.sequence
