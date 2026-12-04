"""Check scenario delivery and run records using an in-memory evidence store."""

import asyncio
import gc
import json
import shutil
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pytest

from incident_platform.scenario import runner
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.runner import (
    CatalogSource,
    RunRequest,
    ScenarioRunRecord,
    run_scenario,
)
from incident_platform.scenario.scheduler import (
    REPLAY_CANCELLED,
    REPLAY_COMPLETED,
    REPLAY_FAILED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    ReplayConfig,
    ReplayControl,
    SubmissionResult,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

REPO_SCENARIOS = Path(__file__).resolve().parents[4] / "scenarios"
SCENARIO_NAMES = {
    SMOKE_IN_ROOM: "smoke-in-room",
    AIR_HANDLER_FAN_FAULT: "air-handler-fan-fault",
}
CELLS = [(scenario_id, condition) for scenario_id in SCENARIO_NAMES for condition in EVIDENCE_VARIANTS]
CASE_TESTS = [
    pytest.param(scenario_id, condition,
                 id=f"{SCENARIO_NAMES[scenario_id]}-{condition.replace('_', '-')}")
    for scenario_id, condition in CELLS
]
ORIGIN = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)
UNPACED = ReplayConfig(ORIGIN, "unpaced")


@dataclass(frozen=True)
class SavedEvidence:
    evidence_id: str
    content: str
    run_id: str
    event_id: str
    received_at: str


class EvidenceIngestionReceiver:
    """Save one record per evidence ID, report repeats and reject conflicts."""

    def __init__(self) -> None:
        self.saved_evidence: dict[str, SavedEvidence] = {}
        self.submissions: list[EvidenceSubmission] = []

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        self.submissions.append(submission)
        evidence = submission.evidence_input
        content = evidence.identity_content()
        known = self.saved_evidence.get(evidence.evidence_id)
        if known is None:
            self.saved_evidence[evidence.evidence_id] = SavedEvidence(
                evidence.evidence_id, content, submission.run_id, submission.event_id,
                submission.received_at,
            )
            return SubmissionResult(SUBMISSION_ACCEPTED, {})
        if known.content == content:
            return SubmissionResult(SUBMISSION_DUPLICATE, {"saved_event_id": known.event_id})
        return SubmissionResult(SUBMISSION_REJECTED, {"code": "EVIDENCE_ID_CONFLICT"})


def fixed_clock(start: datetime = ORIGIN) -> Callable[[], datetime]:
    ticks: Iterator[int] = iter(range(1_000_000))
    return lambda: start + timedelta(seconds=next(ticks))


def fixed_monotonic() -> Callable[[], float]:
    ticks: Iterator[float] = iter([100.0, 100.25, 200.0, 200.25])
    return lambda: next(ticks)


async def no_sleep(_: float) -> None:
    return None


async def run(
    scenario_id: str,
    condition: str,
    *,
    version: str = "sensor_and_staff_reports",
    receiver: Any = None,
    config: ReplayConfig = UNPACED,
    control: ReplayControl | None = None,
    catalog: CatalogSource = REPO_SCENARIOS,
    run_id: str = "scenario_test_run",
) -> tuple[ScenarioRunRecord, EvidenceIngestionReceiver]:
    receiver = receiver if receiver is not None else EvidenceIngestionReceiver()
    record = await run_scenario(
        catalog, RunRequest(scenario_id, version, condition), receiver, config,
        control=control, sleep=no_sleep, clock=fixed_clock(), monotonic=fixed_monotonic(),
        new_run_id=lambda: run_id,
    )
    return record, receiver


# --- End-to-end scenario runs -------------------------------------------------------


@pytest.mark.parametrize(("scenario_id", "condition"), CASE_TESTS)
async def test_scenario_run_keeps_details_and_links_each_record(
    scenario_id: str, condition: str,
) -> None:
    record, receiver = await run(scenario_id, condition)
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "sensor_and_staff_reports", condition)

    assert (record.run_id, record.scenario_id, record.scenario_input_id) == (
        "scenario_test_run", scenario_id, "sensor_and_staff_reports"
    )
    assert record.scenario_instance_id == f"{scenario_id}.{condition}"
    assert record.evidence_variant == condition
    assert record.source_path == loaded.context.source_path
    assert (record.run_origin, record.replay_speed, record.stop_requested) == (
        "2026-10-15T10:00:00.000000Z", "unpaced", False
    )
    assert (record.started_at, record.finished_at, record.duration_ms) == (
        "2026-10-15T10:00:00.000000Z", "2026-10-15T10:00:01.000000Z", 250
    )
    assert record.execution_status == REPLAY_COMPLETED
    assert (record.failure_class, record.failure_details) == (None, None)
    assert record.planned_event_count == len(loaded.events)
    assert [o.event_id for o in record.outcomes] == [e.event_id for e in loaded.events]


    delivered_ids = [s.evidence_input.evidence_id for s in receiver.submissions]
    assert sorted(receiver.saved_evidence) == sorted(set(delivered_ids))
    statuses = [o.result.status for o in record.outcomes]
    assert statuses.count("accepted") == len(set(delivered_ids))
    assert statuses.count("duplicate") == len(delivered_ids) - len(set(delivered_ids))
    assert "rejected" not in statuses
    if condition == "duplicate":
        assert statuses.count("duplicate") >= 1


    for saved_record in receiver.saved_evidence.values():
        assert saved_record.run_id == record.run_id
    for submission in receiver.submissions:
        assert submission.run_id == record.run_id
        assert (submission.scenario_id, submission.scenario_input_id) == (
            record.scenario_id, record.scenario_input_id
        )
        assert submission.observed_at <= submission.received_at


@pytest.mark.parametrize(("scenario_id", "condition"), CASE_TESTS)
async def test_repeated_runs_keep_order_and_results(scenario_id: str, condition: str) -> None:
    first, first_receiver = await run(scenario_id, condition)
    second, second_receiver = await run(scenario_id, condition)
    assert first == second
    assert first_receiver.submissions == second_receiver.submissions


async def test_record_exports_as_json() -> None:
    record, _ = await run(SMOKE_IN_ROOM, "duplicate")
    exported = json.loads(json.dumps(record.to_dict()))
    assert exported["run_id"] == "scenario_test_run"
    assert exported["outcomes"][1] == {
        "event_id": "deliver_room_smoke_alarm.repeat_1", "sequence": 2,
        "result": {"status": "duplicate", "detail": {"saved_event_id": "deliver_room_smoke_alarm"}},
    }


async def test_replay_speed_is_recorded_and_does_not_change_the_run() -> None:
    paced, _ = await run(AIR_HANDLER_FAN_FAULT, "delayed", config=ReplayConfig(ORIGIN, 4))
    unpaced, _ = await run(AIR_HANDLER_FAN_FAULT, "delayed")
    assert paced.replay_speed == "4"
    assert paced.outcomes == unpaced.outcomes


# --- structured invalid-input failures -----------------------------------------------


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param(SMOKE_IN_ROOM, "sensor_and_staff_reports", "irrelevant", "UNKNOWN_EVIDENCE_VARIANT",
                     id="unknown-condition"),
        pytest.param(SMOKE_IN_ROOM, "missing_report_set", BASE_REPORTS, "SCENARIO_NOT_FOUND",
                     id="unknown-version"),
        pytest.param("no-such-scenario", "sensor_and_staff_reports", BASE_REPORTS, "SCENARIO_NOT_FOUND", id="unknown-id"),
    ],
)
async def test_bad_request_yields_a_failed_record(
    scenario_id: str, version: str, condition: str, code: str
) -> None:
    record, receiver = await run(scenario_id, condition, version=version)
    assert record.execution_status == REPLAY_FAILED
    assert record.failure_details is not None
    assert (record.failure_class, record.failure_details["code"]) == ("load_rejected", code)
    assert (record.scenario_id, record.scenario_input_id, record.evidence_variant) == (
        scenario_id, version, condition
    )
    assert (record.scenario_instance_id, record.source_path, record.planned_event_count) == (
        None, None, None
    )
    assert record.outcomes == ()
    assert receiver.submissions == []
    assert record.started_at and record.finished_at


async def test_invalid_catalog_yields_a_failed_record(tmp_path: Path) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(REPO_SCENARIOS, root)
    (root / "fire/notes.txt").write_text("draft", encoding="utf-8")
    record, receiver = await run(AIR_HANDLER_FAN_FAULT, BASE_REPORTS, catalog=root)
    assert record.failure_class == "load_rejected" and record.failure_details is not None
    problems: Any = record.failure_details["problems"]
    assert problems == [{"path": "fire/notes.txt", "code": "UNEXPECTED_FILE", "detail": {}}]
    assert receiver.submissions == []


async def test_bad_replay_config_yields_a_preflight_failure() -> None:
    naive = ReplayConfig(datetime(2026, 10, 15, 10, 0), 1.0)
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, config=naive)
    assert record.failure_details is not None
    assert (record.failure_class, record.failure_details["code"]) == (
        "preflight_rejected", "NAIVE_RUN_ORIGIN"
    )
    assert record.run_origin == "2026-10-15T10:00:00"  # recorded as given
    assert record.scenario_instance_id == "smoke_in_room.clean"
    assert receiver.submissions == []


async def test_ingestion_failure_is_recorded_with_partial_outcomes() -> None:
    class FailingEvidenceReceiver(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            if submission.sequence == 3:
                raise TimeoutError("ingestion timed out")
            return await super().submit(submission)

    record, _ = await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=FailingEvidenceReceiver())
    assert record.execution_status == REPLAY_FAILED
    assert record.failure_class == "ingestion_error"
    assert record.failure_details == {"event_id": "deliver_camera_smoke_report", "sequence": 3,
                                     "error_type": "TimeoutError"}
    assert [o.event_id for o in record.outcomes] == ["deliver_room_smoke_alarm", "deliver_high_heat_reading"]


async def test_id_clash_is_a_structured_rejection_not_a_second_record() -> None:
    receiver = EvidenceIngestionReceiver()
    await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=receiver)
    clashing = EvidenceIngestionReceiver()
    clashing.saved_evidence = {
        k: SavedEvidence(v.evidence_id, "other content", v.run_id, v.event_id, v.received_at)
        for k, v in receiver.saved_evidence.items()
    }
    record, _ = await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=clashing)
    assert {o.result.status for o in record.outcomes} == {"rejected"}
    assert len(clashing.saved_evidence) == len(receiver.saved_evidence)


# --- stop control ------------------------------------------------------------------


async def test_stop_before_start_cancels_without_delivery() -> None:
    control = ReplayControl()
    control.request_stop()
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, control=control)
    assert (record.execution_status, record.stop_requested) == (REPLAY_CANCELLED, True)
    assert (record.failure_class, record.failure_details) == (
        "stopped", {"delivered_event_count": 0}
    )
    assert record.outcomes == ()
    assert receiver.submissions == []


@pytest.mark.parametrize(("scenario_id", "delivered_ids", "pace"), [
    pytest.param(SMOKE_IN_ROOM, ("deliver_room_smoke_alarm", "deliver_high_heat_reading"), 1.0, id="during-paced-run"),
    pytest.param(AIR_HANDLER_FAN_FAULT, ("deliver_fan_fault_report", "deliver_room_temperature_reading", "deliver_higher_room_temperature_reading"), "unpaced",
                 id="during-unpaced-run"),
])
async def test_stop_between_events_keeps_delivered_records(
    scenario_id: str, delivered_ids: tuple[str, ...], pace: float | Literal["unpaced"],
) -> None:
    control = ReplayControl()
    stop_after = len(delivered_ids)

    class ReceiverThatStopsAfterSubmission(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            result = await super().submit(submission)
            if submission.sequence == stop_after:
                control.request_stop()
            return result

    record, receiver = await run(scenario_id, BASE_REPORTS, receiver=ReceiverThatStopsAfterSubmission(), control=control,
                             config=ReplayConfig(ORIGIN, pace))
    assert record.execution_status == REPLAY_CANCELLED
    assert tuple(outcome.event_id for outcome in record.outcomes) == delivered_ids
    assert len(receiver.submissions) == stop_after
    assert (record.failure_class, record.failure_details) == (
        "stopped", {"delivered_event_count": stop_after}
    )
    assert record.planned_event_count == 4


async def test_stop_interrupts_a_long_real_wait() -> None:
    control = ReplayControl()
    receiver = EvidenceIngestionReceiver()
    # Real time: the first wait is 2 s; the stop arrives after 50 ms.
    asyncio.get_running_loop().call_later(0.05, control.request_stop)
    record = await asyncio.wait_for(
        run_scenario(
            REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS), receiver,
            ReplayConfig(ORIGIN, 1.0), control=control,
        ),
        timeout=1.5,
    )
    assert record.execution_status == REPLAY_CANCELLED
    assert receiver.submissions == []
    assert record.duration_ms < 1500


async def test_stop_after_the_last_event_leaves_the_run_completed() -> None:
    control = ReplayControl()

    class ReceiverThatStopsAfterLastSubmission(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            result = await super().submit(submission)
            if submission.sequence == 4:
                control.request_stop()
            return result

    record, _ = await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=ReceiverThatStopsAfterLastSubmission(), control=control)
    assert (record.execution_status, record.stop_requested) == (REPLAY_COMPLETED, True)
    assert (record.failure_class, record.failure_details) == (None, None)
    assert len(record.outcomes) == record.planned_event_count == 4


async def test_unreadable_catalog_still_yields_a_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(self: Path) -> bytes:
        raise PermissionError(f"access denied: {self}")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS)
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "load_error")
    assert record.failure_details == {"error_type": "PermissionError"}
    assert receiver.submissions == []


@pytest.mark.parametrize(
    "make_record",
    [
        pytest.param(lambda: run(SMOKE_IN_ROOM, "irrelevant"), id="load-rejected"),
        pytest.param(
            lambda: run(SMOKE_IN_ROOM, BASE_REPORTS,
                        config=ReplayConfig(datetime(2026, 10, 15), 1.0)),
            id="preflight-rejected",
        ),
    ],
)
async def test_failed_records_export_as_json(make_record: Any) -> None:
    record, _ = await make_record()
    exported = json.loads(json.dumps(record.to_dict()))
    assert exported["execution_status"] == "failed"
    assert exported["failure_class"] in {"load_rejected", "preflight_rejected"}


async def test_record_uses_run_record_names_where_they_overlap() -> None:
    record, _ = await run(SMOKE_IN_ROOM, BASE_REPORTS)
    run_record_names = {
        "run_id", "scenario_id", "scenario_input_id", "scenario_instance_id",
        "evidence_variant", "started_at", "finished_at", "duration_ms", "execution_status",
        "failure_class", "failure_details",
    }
    assert run_record_names <= set(record.to_dict())


async def test_task_cancellation_propagates() -> None:
    class CancellingEvidenceReceiver(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=CancellingEvidenceReceiver())


async def test_default_runs_finish_with_distinct_ids_and_utc_times() -> None:
    receiver = EvidenceIngestionReceiver()
    request = RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)
    first = await run_scenario(REPO_SCENARIOS, request, receiver, UNPACED)
    second = await run_scenario(REPO_SCENARIOS, request, EvidenceIngestionReceiver(), UNPACED)
    assert first.execution_status == second.execution_status == REPLAY_COMPLETED
    assert len(first.run_id) == len(second.run_id) == 36
    assert first.run_id != second.run_id
    assert first.started_at.endswith("Z") and first.finished_at >= first.started_at
    assert first.duration_ms >= 0


async def test_naive_clock_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        await run_scenario(
            REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS),
            EvidenceIngestionReceiver(), UNPACED, clock=lambda: datetime(2026, 1, 1),
        )


# --- review #59: pacing failures, task cleanup, exported paths, concurrent runs ------


class FailingSleep:
    def __init__(self, fail_on_call: int) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    async def __call__(self, seconds: float) -> None:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("timer unavailable")


@pytest.mark.parametrize("with_control", [False, True], ids=["no-control", "with-control"])
@pytest.mark.parametrize(("fail_on_call", "delivered"), [(1, []), (2, ["deliver_room_smoke_alarm"])])
async def test_failed_wait_yields_a_pacing_record_and_no_later_delivery(
    with_control: bool, fail_on_call: int, delivered: list[str]
) -> None:
    receiver = EvidenceIngestionReceiver()
    record = await run_scenario(
        REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS), receiver,
        ReplayConfig(ORIGIN, 1.0), control=ReplayControl() if with_control else None,
        sleep=FailingSleep(fail_on_call), clock=fixed_clock(), monotonic=fixed_monotonic(),
        new_run_id=lambda: "run-pacing",
    )
    next_event = ["deliver_room_smoke_alarm", "deliver_high_heat_reading"][len(delivered)]
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "pacing_error")
    assert record.failure_details == {
        "event_id": next_event, "sequence": len(delivered) + 1, "error_type": "RuntimeError",
    }
    assert [s.event_id for s in receiver.submissions] == delivered
    assert [o.event_id for o in record.outcomes] == delivered


async def test_controlled_wait_leaves_no_unretrieved_task_exception() -> None:
    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        await run_scenario(
            REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS),
            EvidenceIngestionReceiver(), ReplayConfig(ORIGIN, 1.0), control=ReplayControl(),
            sleep=FailingSleep(1),
        )
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert reported == []


async def test_cancelling_during_a_controlled_wait_cleans_up_its_tasks() -> None:
    receiver = EvidenceIngestionReceiver()
    before = asyncio.all_tasks()
    task = asyncio.ensure_future(run_scenario(
        REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS), receiver,
        ReplayConfig(ORIGIN, 1e-3), control=ReplayControl(),
    ))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before  # no sleeper or stop-waiter left behind
    assert receiver.submissions == []


async def test_exported_records_carry_no_host_paths(tmp_path: Path) -> None:
    record, _ = await run(SMOKE_IN_ROOM, BASE_REPORTS, catalog=tmp_path / "missing-catalog")
    exported = json.dumps(record.to_dict())
    assert record.failure_class == "load_rejected"
    assert record.failure_details == {
        "problems": [{"path": ".", "code": "CATALOG_ROOT_NOT_FOUND", "detail": {}}]
    }
    assert str(tmp_path) not in exported and tmp_path.as_posix() not in exported


async def test_concurrent_runs_stay_separate_in_shared_logs() -> None:
    receiver = EvidenceIngestionReceiver()
    fire_stop = ReplayControl()

    async def stop_fire_after_two() -> None:
        while len([s for s in receiver.submissions if s.run_id == "run-fire"]) < 2:
            await asyncio.sleep(0)
        fire_stop.request_stop()

    async def yielding_sleep(_: float) -> None:
        await asyncio.sleep(0)  # interleave the two runs

    def start(scenario_id: str, run_id: str, control: ReplayControl) -> Any:
        return run_scenario(
            REPO_SCENARIOS, RunRequest(scenario_id, "sensor_and_staff_reports", BASE_REPORTS), receiver,
            ReplayConfig(ORIGIN, 1.0), control=control, sleep=yielding_sleep,
            new_run_id=lambda: run_id,
        )

    fire, equipment, _ = await asyncio.gather(
        start(SMOKE_IN_ROOM, "run-fire", fire_stop),
        start(AIR_HANDLER_FAN_FAULT, "run-equipment", ReplayControl()),
        stop_fire_after_two(),
    )
    assert (fire.execution_status, len(fire.outcomes)) == (REPLAY_CANCELLED, 2)
    assert (equipment.execution_status, len(equipment.outcomes)) == (REPLAY_COMPLETED, 4)
    for record in (fire, equipment):
        run_submissions = [s for s in receiver.submissions if s.run_id == record.run_id]
        assert [s.event_id for s in run_submissions] == [o.event_id for o in record.outcomes]
        assert {s.scenario_id for s in run_submissions} == {record.scenario_id}


async def test_same_scenario_twice_concurrently_keeps_each_run_ordered() -> None:
    # This pre-DATA reference receiver is intentionally process-global. Run-scoped
    # the ingestion tests cover evidence registration; this
    # scheduler test asserts only per-run ordering and tagging.
    receiver = EvidenceIngestionReceiver()

    async def yielding_sleep(_: float) -> None:
        await asyncio.sleep(0)

    first, second = await asyncio.gather(*(
        run_scenario(
            REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", "duplicate"), receiver,
            ReplayConfig(ORIGIN, 1.0), sleep=yielding_sleep, new_run_id=lambda r=run_id: r,
        )
        for run_id in ("run-a", "run-b")
    ))
    loaded = load_scenario_run(REPO_SCENARIOS, SMOKE_IN_ROOM, "sensor_and_staff_reports", "duplicate")
    for record in (first, second):
        submission_ids = [s.event_id for s in receiver.submissions if s.run_id == record.run_id]
        assert submission_ids == [e.event_id for e in loaded.events]
        assert record.execution_status == REPLAY_COMPLETED


@pytest.mark.parametrize(
    ("speed", "recorded"),
    [
        pytest.param(10**400, "<int of 1329 bits>", id="int-beyond-float-range"),
        pytest.param(10**5000, "<int of 16610 bits>", id="int-beyond-repr-limit"),
    ],
)
async def test_huge_integer_speed_yields_a_failed_record(speed: int, recorded: str) -> None:
    # Regression: a raw OverflowError escaped run_scenario and no record was written.
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, config=ReplayConfig(ORIGIN, speed))
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "preflight_rejected")
    assert record.failure_details == {"code": "INVALID_REPLAY_SPEED", "detail": {"speed": recorded}}
    assert record.replay_speed == recorded
    assert receiver.submissions == []
    json.dumps(record.to_dict())


@pytest.mark.parametrize(
    "origin",
    [
        pytest.param(datetime.min.replace(tzinfo=timezone(timedelta(hours=14))),
                     id="min-at-utc-plus-14"),
        pytest.param(datetime.max.replace(tzinfo=timezone(timedelta(hours=-12))),
                     id="max-at-utc-minus-12"),
    ],
)
async def test_origin_outside_utc_range_yields_a_failed_record(origin: datetime) -> None:
    # Regression: astimezone(UTC) raised a raw OverflowError in replay preflight and
    # again while the runner recorded run_origin, so no record was produced.
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, config=ReplayConfig(origin, 1.0))
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "preflight_rejected")
    assert record.failure_details == {
        "code": "TIMESTAMP_OUT_OF_RANGE", "detail": {"run_origin": origin.isoformat()},
    }
    assert record.run_origin == origin.isoformat()  # recorded as given, not normalized
    assert receiver.submissions == []
    json.dumps(record.to_dict())


async def test_origin_near_the_datetime_limit_is_recorded_in_utc() -> None:
    origin = datetime.min.replace(tzinfo=timezone(timedelta(hours=-1)))
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, config=ReplayConfig(origin, 1.0))
    assert record.execution_status == REPLAY_COMPLETED
    assert record.run_origin == "0001-01-01T01:00:00.000000Z"
    assert receiver.submissions[0].observed_at == "0001-01-01T01:00:00.000000Z"


async def test_invalid_evidence_delivery_result_saves_a_failure() -> None:
    class ReceiverWithInvalidResult(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> Any:
            await super().submit(submission)
            return None if submission.sequence == 2 else SubmissionResult(SUBMISSION_ACCEPTED, {})

    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, receiver=ReceiverWithInvalidResult())
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "ingestion_error")
    assert record.failure_details == {
        "event_id": "deliver_high_heat_reading", "sequence": 2, "error_type": "InvalidSubmissionResult",
    }
    assert [o.event_id for o in record.outcomes] == ["deliver_room_smoke_alarm"]
    assert len(receiver.submissions) == 2


async def test_recorded_outcomes_do_not_change_with_the_receivers_reply() -> None:
    returned: list[dict[str, object]] = []

    class ReceiverWithEditableResult(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            detail: dict[str, object] = {"code": "STORED", "event": submission.event_id}
            returned.append(detail)
            await super().submit(submission)
            return SubmissionResult(SUBMISSION_ACCEPTED, detail)

    record, _ = await run(AIR_HANDLER_FAN_FAULT, BASE_REPORTS, receiver=ReceiverWithEditableResult())
    before = json.dumps(record.to_dict())
    for detail in returned:
        detail["code"] = "TAMPERED"
    assert json.dumps(record.to_dict()) == before
    assert all(o.result.detail["code"] == "STORED" for o in record.outcomes)


# --- runner inputs are dataclasses: their annotations are not enforced at runtime ---


@pytest.mark.parametrize(
    ("origin", "recorded"),
    [pytest.param(None, "<NoneType>", id="none"),
     pytest.param(1_760_000_000, "<int>", id="epoch-int"),
     pytest.param("2026-10-15T10:00:00Z", "2026-10-15T10:00:00Z", id="string")],
)
async def test_run_origin_of_the_wrong_type_yields_a_failed_record(
    origin: Any, recorded: str
) -> None:
    # Regression: _origin() read origin.tzinfo and raised AttributeError, no record.
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, config=ReplayConfig(origin, 1.0))
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "preflight_rejected")
    assert record.failure_details == {
        "code": "INVALID_RUN_ORIGIN", "detail": {"run_origin_type": type(origin).__name__},
    }
    assert record.run_origin == recorded
    assert receiver.submissions == []
    json.dumps(record.to_dict())


async def test_request_fields_of_the_wrong_type_are_rejected_before_loading() -> None:
    # Regression: object() reached the loader's rejection detail and the record,
    # which then failed to export as JSON.
    receiver = EvidenceIngestionReceiver()
    record = await run_scenario(
        REPO_SCENARIOS, RunRequest(SMOKE_IN_ROOM, 1, object()), receiver, UNPACED,
        clock=fixed_clock(), monotonic=fixed_monotonic(), new_run_id=lambda: "run-types",
    )
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "load_rejected")
    assert record.failure_details == {
        "code": "INVALID_RUN_REQUEST",
        "detail": {"field_types": {"scenario_input_id": "int", "evidence_variant": "object"}},
    }
    assert (record.scenario_id, record.scenario_input_id, record.evidence_variant) == (
        SMOKE_IN_ROOM, "<int>", "<object>"
    )
    assert receiver.submissions == []
    json.dumps(record.to_dict())


async def _failing(kind: str) -> ScenarioRunRecord:
    class Raising(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise RuntimeError("down")

    class Malformed(EvidenceIngestionReceiver):
        async def submit(self, submission: EvidenceSubmission) -> Any:
            return None

    async def failing_sleep(_: float) -> None:
        raise RuntimeError("timer")

    stopped = ReplayControl()
    stopped.request_stop()
    request = RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS)
    paced = ReplayConfig(ORIGIN, 1.0)
    cases: dict[str, Any] = {
        "unknown-condition": (RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", "irrelevant"), UNPACED, {}),
        "wrong-request-type": (RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", object()), UNPACED, {}),
        "naive-origin": (request, ReplayConfig(datetime(2026, 1, 1), 1.0), {}),
        "origin-not-datetime": (request, ReplayConfig(None, 1.0), {}),
        "huge-speed": (request, ReplayConfig(ORIGIN, 10**5000), {}),
        "receiver-raises": (request, UNPACED, {"receiver": Raising()}),
        "malformed-result": (request, UNPACED, {"receiver": Malformed()}),
        "pacing-fails": (request, paced, {"sleep": failing_sleep}),
        "stopped": (request, paced, {"control": stopped}),
    }
    run_request, config, extra = cases[kind]
    return await run_scenario(
        REPO_SCENARIOS, run_request, extra.pop("receiver", EvidenceIngestionReceiver()), config,
        **{"sleep": no_sleep, **extra},
    )


@pytest.mark.parametrize("kind", [
    "unknown-condition", "wrong-request-type", "naive-origin", "origin-not-datetime",
    "huge-speed", "receiver-raises", "malformed-result", "pacing-fails", "stopped",
])
async def test_every_failed_or_cancelled_record_exports_as_json(kind: str) -> None:
    record = await _failing(kind)
    assert record.execution_status in {REPLAY_FAILED, REPLAY_CANCELLED}
    assert record.failure_class is not None
    exported = json.loads(json.dumps(record.to_dict()))
    assert exported["failure_class"] == record.failure_class


# --- a batch validates the catalog once ----------------------------------------------


async def test_batch_runs_from_one_validated_catalog_match_runs_from_the_root() -> None:
    seeds = load_seed_catalog(REPO_SCENARIOS)
    for scenario_id, condition in CELLS:
        from_seeds, _ = await run(scenario_id, condition, catalog=seeds)
        from_root, _ = await run(scenario_id, condition)
        assert from_seeds == from_root
        assert from_seeds.execution_status == REPLAY_COMPLETED


async def test_batch_runs_do_not_read_the_catalog_again(tmp_path: Path) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(REPO_SCENARIOS, root)
    seeds = load_seed_catalog(root)
    shutil.rmtree(root)  # a run that re-read or re-validated the files would fail
    record, _ = await run(SMOKE_IN_ROOM, "conflicting", catalog=seeds)
    assert record.execution_status == REPLAY_COMPLETED
    assert record.source_path == "fire/smoke_in_room/sensor_and_staff_reports.json"


@pytest.mark.parametrize(("make", "type_name"), [
    pytest.param(lambda: str(REPO_SCENARIOS), "str", id="root-as-string"),
    pytest.param(lambda: ("fire/smoke_in_room/sensor_and_staff_reports.json",), "tuple", id="tuple-of-paths"),
    # Each seed can pass its checks while the list still lacks the full catalog.
    pytest.param(lambda: load_seed_catalog(REPO_SCENARIOS).seeds, "tuple",
                 id="tuple-of-validated-seeds"),
    pytest.param(lambda: list(load_seed_catalog(REPO_SCENARIOS)), "list", id="list-of-seeds"),
])
async def test_wrong_catalog_type_is_a_recorded_rejection(
    make: Callable[[], Any], type_name: str
) -> None:
    record, receiver = await run(SMOKE_IN_ROOM, BASE_REPORTS, catalog=make())
    assert (record.execution_status, record.failure_class) == (REPLAY_FAILED, "load_rejected")
    assert record.failure_details == {
        "code": "INVALID_CATALOG_SOURCE", "detail": {"type": type_name}
    }
    assert receiver.submissions == []
    json.dumps(record.to_dict())


async def test_catalog_root_is_loaded_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reading and validating every file used to block every other run on the loop.
    threads: list[bool] = []
    original = runner.load_scenario_run

    def recording(*args: Any) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return original(*args)

    monkeypatch.setattr(runner, "load_scenario_run", recording)
    record, _ = await run(AIR_HANDLER_FAN_FAULT, "missing")
    assert record.execution_status == REPLAY_COMPLETED
    assert threads == [False]


async def test_run_is_selected_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # Preparing a run from the checked catalog can block other runs.
    threads: list[bool] = []
    original = runner.select_scenario_run

    def recording(*args: Any) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return original(*args)

    monkeypatch.setattr(runner, "select_scenario_run", recording)
    catalog = load_seed_catalog(REPO_SCENARIOS)
    record, _ = await run(SMOKE_IN_ROOM, "delayed", catalog=catalog)
    assert record.execution_status == REPLAY_COMPLETED
    assert threads == [False]


# --- cancelling a run while it is prepared off the event loop ------------------------


class GatedSelection:
    """Holds select_scenario_run in its worker thread until released."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = 0
        self._original = runner.select_scenario_run

    def __call__(self, *args: Any) -> Any:
        self.calls += 1
        self.started.set()
        self.release.wait(timeout=10)
        try:
            return self._original(*args)
        finally:
            self.finished.set()


def start_run(receiver: EvidenceIngestionReceiver, **kwargs: Any) -> "asyncio.Future[ScenarioRunRecord]":
    return asyncio.ensure_future(run_scenario(
        load_seed_catalog(REPO_SCENARIOS), RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS),
        receiver, kwargs.pop("config", UNPACED), **kwargs,
    ))


async def test_cancel_before_preparation_starts_prepares_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = GatedSelection()
    monkeypatch.setattr(runner, "select_scenario_run", gate)
    receiver = EvidenceIngestionReceiver()
    task = start_run(receiver)
    task.cancel()  # before the task's first step
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (gate.calls, receiver.submissions) == (0, [])


async def test_cancel_while_preparation_is_queued_never_runs_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The run has handed its preparation to the executor, but the only worker is busy:
    # cancelling the run cancels the queued job, so it never starts.
    gate = GatedSelection()
    monkeypatch.setattr(runner, "select_scenario_run", gate)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    busy = threading.Event()
    occupied = loop.run_in_executor(executor, busy.wait, 10)
    receiver = EvidenceIngestionReceiver()
    stepped: list[str] = []
    task = start_run(receiver, new_run_id=lambda: stepped.append("run-q") or "run-q")
    await asyncio.sleep(0)  # the run's first step queues its preparation
    assert stepped == ["run-q"] and not gate.started.is_set()  # queued, not running
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    busy.set()
    await occupied
    executor.shutdown(wait=True)  # runs every job still queued
    assert (gate.calls, receiver.submissions) == (0, [])


async def test_cancel_during_preparation_lets_the_worker_finish_and_delivers_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A worker thread cannot be interrupted: cancelling the run stops waiting for it,
    # and the worker finishes while the caller discards its result.
    gate = GatedSelection()
    monkeypatch.setattr(runner, "select_scenario_run", gate)
    receiver = EvidenceIngestionReceiver()
    task = start_run(receiver)
    assert await asyncio.to_thread(gate.started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.release.set()
    assert await asyncio.to_thread(gate.finished.wait, 5)
    await asyncio.sleep(0)
    assert receiver.submissions == []


async def test_cancel_after_preparation_before_the_first_event_delivers_nothing() -> None:
    waiting = asyncio.Event()

    async def blocking_sleep(_: float) -> None:
        waiting.set()
        await asyncio.Event().wait()  # until cancelled

    receiver = EvidenceIngestionReceiver()
    # The first event is at 2 000 ms, so a paced run waits before delivering it.
    task = start_run(receiver, config=ReplayConfig(ORIGIN, 1.0), sleep=blocking_sleep)
    await asyncio.wait_for(waiting.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert receiver.submissions == []


# --- the injected run-ID source ------------------------------------------------------


@pytest.mark.parametrize(("value", "error"), [
    pytest.param(object(), TypeError, id="not-a-string"),
    pytest.param(None, TypeError, id="none"),
    pytest.param("", ValueError, id="empty"),
    pytest.param(" run-1", ValueError, id="surrounding-whitespace"),
    pytest.param("run/1", ValueError, id="outside-the-stable-id-alphabet"),
    pytest.param("r" * 129, ValueError, id="too-long"),
])
async def test_invalid_run_id_is_a_programming_error_before_anything_runs(
    value: Any, error: type[Exception], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: the value was copied into submissions and the record, so a
    # non-string made json.dumps(record.to_dict()) fail and "" was accepted.
    prepared: list[object] = []
    monkeypatch.setattr(runner, "select_scenario_run", lambda *a: prepared.append(a))
    receiver = EvidenceIngestionReceiver()
    with pytest.raises(error):
        await run_scenario(
            load_seed_catalog(REPO_SCENARIOS), RunRequest(SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS),
            receiver, UNPACED, sleep=no_sleep, new_run_id=lambda: value,
        )
    assert (prepared, receiver.submissions) == ([], [])


@pytest.mark.parametrize("run_id", ["scenario_test_run", "a" * 128, "batch:smoke.fire_run"])
async def test_stable_run_ids_are_accepted(run_id: str) -> None:
    record, receiver = await run(SMOKE_IN_ROOM, "missing", run_id=run_id)
    assert record.run_id == run_id and {s.run_id for s in receiver.submissions} == {run_id}
    assert {evidence.run_id for evidence in receiver.saved_evidence.values()} == {run_id}
