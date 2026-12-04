"""Check when the scenario sends each evidence item."""

import ast
import asyncio
import dataclasses
import json
import math
from datetime import UTC, datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from incident_platform.contracts.errors import NULL_NOT_ALLOWED
from incident_platform.scenario import scheduler
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import BASE_REPORTS, EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext, load_scenario_run
from incident_platform.scenario.scheduler import (
    REPLAY_CANCELLED,
    REPLAY_COMPLETED,
    REPLAY_CONTEXT_MISMATCH,
    REPLAY_FAILED,
    SUBMISSION_ACCEPTED,
    SUBMISSION_DUPLICATE,
    SUBMISSION_REJECTED,
    EvidenceSubmission,
    ReplayConfig,
    ReplayControl,
    ReplayPreflightError,
    ReplayResult,
    SubmissionResult,
    build_submissions,
    describe_speed,
    replay,
    utc_text,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS, generate_variant

REPO_SCENARIOS = Path(__file__).resolve().parents[4] / "scenarios"
TIED_TIMES_SAMPLE = Path(__file__).parents[1] / "test_data" / "scenario" / "fire_case_variant_inputs.json"
SCENARIO_IDS = (
    pytest.param(SMOKE_IN_ROOM, id="smoke-in-room"),
    pytest.param(AIR_HANDLER_FAN_FAULT, id="air-handler-fan-fault"),
)
ORIGIN = datetime(2026, 10, 15, 17, 0, tzinfo=timezone(timedelta(hours=7)))
ACCEPTED = SubmissionResult(SUBMISSION_ACCEPTED, {})
RUN_ID = "evidence-delivery-run"


class RecordingEvidenceReceiver:
    def __init__(self) -> None:
        self.submissions: list[EvidenceSubmission] = []

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        self.submissions.append(submission)
        return ACCEPTED


class ReceiverThatChecksDuplicates(RecordingEvidenceReceiver):
    """Treat a repeated evidence ID as a duplicate."""

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        seen = {s.evidence_input.evidence_id for s in self.submissions}
        self.submissions.append(submission)
        if submission.evidence_input.evidence_id in seen:
            return SubmissionResult(SUBMISSION_DUPLICATE, {})
        return ACCEPTED


class RecordingSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def loaded(scenario_id: str, condition: str) -> LoadedScenario:
    return load_scenario_run(REPO_SCENARIOS, scenario_id, "sensor_and_staff_reports", condition)


def tie_scenario(condition: EvidenceVariant) -> LoadedScenario:
    """Evidence delivery and repeated delivery share timeline offsets."""
    base = load_scenario_base_json(TIED_TIMES_SAMPLE.read_text(encoding="utf-8"))
    instance = generate_variant(base, condition).instance
    context = ScenarioRunContext(
        instance.scenario_id, instance.scenario_input_id, instance.scenario_instance_id,
        instance.evidence_variant, "fire/test-fire-base/sample-fire-timeline.json",
    )
    return LoadedScenario(context, instance.events)


async def run(
    scenario: LoadedScenario, speed: float | str = "unpaced", receiver: RecordingEvidenceReceiver | None = None
) -> tuple[ReplayResult, RecordingEvidenceReceiver, RecordingSleep]:
    receiver = receiver or RecordingEvidenceReceiver()
    sleep = RecordingSleep()
    result = await replay(scenario, receiver, ReplayConfig(ORIGIN, speed), run_id=RUN_ID, sleep=sleep)
    return result, receiver, sleep


def delivered(receiver: RecordingEvidenceReceiver) -> list[tuple[str, str]]:
    return [(s.event_id, s.received_at) for s in receiver.submissions]


# --- delivery order and repeat runs -------------------------------------------------------


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
async def test_delivery_follows_the_loaded_stream(scenario_id: str, condition: str) -> None:
    scenario = loaded(scenario_id, condition)
    result, receiver, _ = await run(scenario)
    assert [s.event_id for s in receiver.submissions] == [e.event_id for e in scenario.events]
    assert [s.sequence for s in receiver.submissions] == list(range(1, len(scenario.events) + 1))
    assert all(
        (s.scenario_id, s.scenario_input_id)
        == (scenario.context.scenario_id, scenario.context.scenario_input_id)
        for s in receiver.submissions
    )
    assert result.status == REPLAY_COMPLETED
    assert [o.event_id for o in result.outcomes] == [e.event_id for e in scenario.events]


async def test_identical_scenario_and_config_replay_identically() -> None:
    first, first_receiver, first_sleep = await run(loaded(SMOKE_IN_ROOM, "duplicate"), 2.0)
    second, second_receiver, second_sleep = await run(loaded(SMOKE_IN_ROOM, "duplicate"), 2.0)
    assert first == second
    assert first_receiver.submissions == second_receiver.submissions
    assert first_sleep.waits == second_sleep.waits


@pytest.mark.parametrize("speed", [0.5, 1, 1.0, 10.0, 1000.0, "unpaced"])
async def test_replay_speed_never_changes_order_or_times(speed: float | str) -> None:
    _, reference, _ = await run(loaded(AIR_HANDLER_FAN_FAULT, "delayed"), 1.0)
    _, receiver, _ = await run(loaded(AIR_HANDLER_FAN_FAULT, "delayed"), speed)
    assert receiver.submissions == reference.submissions


@pytest.mark.parametrize("speed", [0.5, 1.0, 4.0])
async def test_waits_are_offset_gaps_scaled_by_speed(speed: float) -> None:
    scenario = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    _, _, sleep = await run(scenario, speed)
    offsets = [0] + [e.received_offset_ms for e in scenario.events]
    gaps = [b - a for a, b in pairwise(offsets) if b > a]
    assert sleep.waits == pytest.approx([gap / 1000 / speed for gap in gaps])
    assert sum(sleep.waits) == pytest.approx(scenario.events[-1].received_offset_ms / 1000 / speed)


async def test_unpaced_replay_never_sleeps() -> None:
    _, receiver, sleep = await run(loaded(SMOKE_IN_ROOM, "duplicate"), "unpaced")
    assert sleep.waits == []
    assert len(receiver.submissions) == 6


# --- tied, delayed, duplicate and conflicting events -----------------------------


async def test_tied_events_follow_sequence_without_a_wait_between_them() -> None:
    scenario = tie_scenario("duplicate")
    _, receiver, sleep = await run(scenario, 1.0)
    assert delivered(receiver)[:2] == [
        ("deliver_smoke_report", "2026-10-15T10:00:00.500000Z"),
        ("deliver_smoke_report.repeat_1", "2026-10-15T10:00:00.500000Z"),
    ]
    assert sleep.waits[:2] == [0.5, 1.0]  # 0 → 500 ms, then 500 → 1500 ms; no wait at the tie


async def test_injected_event_tied_with_timeline_event_comes_after_it() -> None:
    _, receiver, _ = await run(tie_scenario("conflicting"))
    assert [s.event_id for s in receiver.submissions] == [
        "deliver_smoke_report", "deliver_heat_report", "deliver_normal_heat_report", "deliver_staff_report"
    ]
    assert receiver.submissions[1].received_at == receiver.submissions[2].received_at


async def test_delayed_evidence_keeps_observed_time_and_arrives_late() -> None:
    _, receiver, _ = await run(loaded(AIR_HANDLER_FAN_FAULT, "delayed"))
    fan = next(s for s in receiver.submissions if s.evidence_input.evidence_id == "ev-ahu-3-fan-fault")
    assert (fan.observed_at, fan.received_at) == (
        "2026-10-15T10:00:00.000000Z", "2026-10-15T10:05:01.000000Z"
    )
    later_observed = [s for s in receiver.submissions if s.observed_at > fan.observed_at]
    assert [s.event_id for s in receiver.submissions].index(fan.event_id) == 2
    assert all(s.observed_at <= s.received_at for s in receiver.submissions)
    assert len(later_observed) == 3


async def test_old_evidence_keeps_its_observed_time_before_the_scenario_start() -> None:
    _, receiver, _ = await run(loaded(SMOKE_IN_ROOM, "stale_irrelevant"))
    stale = next(s for s in receiver.submissions if s.event_id == "deliver_old_smoke_test_alarm")
    assert (stale.observed_at, stale.received_at) == (
        "2026-10-14T10:00:00.000000Z", "2026-10-15T10:00:08.000000Z"
    )


async def test_duplicate_is_submitted_again_and_reported_by_ingestion() -> None:
    result, receiver, _ = await run(loaded(SMOKE_IN_ROOM, "duplicate"), receiver=ReceiverThatChecksDuplicates())
    alarms = [s for s in receiver.submissions if s.evidence_input.evidence_id == "ev-sd-201-alarm"]
    assert [s.event_id for s in alarms] == ["deliver_room_smoke_alarm", "deliver_room_smoke_alarm.repeat_1", "deliver_room_smoke_alarm.repeat_2"]
    assert len({s.evidence_input.identity_content() for s in alarms}) == 1
    assert [(o.event_id, o.result.status) for o in result.outcomes] == [
        ("deliver_room_smoke_alarm", "accepted"), ("deliver_room_smoke_alarm.repeat_1", "duplicate"), ("deliver_high_heat_reading", "accepted"),
        ("deliver_camera_smoke_report", "accepted"), ("deliver_room_smoke_alarm.repeat_2", "duplicate"), ("deliver_guard_smoke_report", "accepted"),
    ]


async def test_conflicting_claims_are_both_submitted_without_annotations() -> None:
    _, receiver, _ = await run(loaded(SMOKE_IN_ROOM, "conflicting"))
    ids = {s.evidence_input.evidence_id for s in receiver.submissions}
    assert {"guard_report_of_clear_room", "ev-sd-201-alarm", "camera_smoke_at_room_door"} <= ids
    fields = {f.name for f in dataclasses.fields(EvidenceSubmission)}
    assert fields == {"run_id", "scenario_id", "scenario_input_id", "event_id", "sequence",
                      "observed_at", "received_at", "evidence_input"}


# --- timestamps -----------------------------------------------------------------------


def test_timestamps_are_utc_with_microseconds() -> None:
    submissions = build_submissions(loaded(SMOKE_IN_ROOM, BASE_REPORTS),
                                    ReplayConfig(ORIGIN, 1.0), RUN_ID)
    assert [(s.observed_at, s.received_at) for s in submissions] == [
        ("2026-10-15T10:00:00.000000Z", "2026-10-15T10:00:02.000000Z"),
        ("2026-10-15T10:00:03.000000Z", "2026-10-15T10:00:05.000000Z"),
        ("2026-10-15T10:00:15.000000Z", "2026-10-15T10:00:20.000000Z"),
        ("2026-10-15T10:01:30.000000Z", "2026-10-15T10:02:00.000000Z"),
    ]


def test_equivalent_origins_in_other_zones_give_identical_submissions() -> None:
    scenario = loaded(SMOKE_IN_ROOM, "delayed")
    utc_origin = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)
    assert build_submissions(scenario, ReplayConfig(ORIGIN, 1.0), RUN_ID) == build_submissions(
        scenario, ReplayConfig(utc_origin, 1.0), RUN_ID
    )


async def test_result_records_the_normalized_origin() -> None:
    result, _, _ = await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS))
    assert result.run_origin == "2026-10-15T10:00:00.000000Z"


# --- configuration and failures ----------------------------------------------------


@pytest.mark.parametrize(
    ("origin", "speed", "code"),
    [
        pytest.param(datetime(2026, 10, 15, 10, 0), 1.0, "NAIVE_RUN_ORIGIN", id="naive-origin"),
        pytest.param(ORIGIN, 0, "INVALID_REPLAY_SPEED", id="zero"),
        pytest.param(ORIGIN, -1.0, "INVALID_REPLAY_SPEED", id="negative"),
        pytest.param(ORIGIN, float("nan"), "INVALID_REPLAY_SPEED", id="nan"),
        pytest.param(ORIGIN, float("inf"), "INVALID_REPLAY_SPEED", id="infinite"),
        pytest.param(ORIGIN, True, "INVALID_REPLAY_SPEED", id="bool"),
        pytest.param(ORIGIN, "fast", "INVALID_REPLAY_SPEED", id="unknown-mode"),
        # Used to raise a raw OverflowError while converting to float.
        pytest.param(ORIGIN, 10**400, "INVALID_REPLAY_SPEED", id="int-beyond-float-range"),
        pytest.param(ORIGIN, -(10**400), "INVALID_REPLAY_SPEED", id="negative-int-beyond-float"),
        pytest.param(ORIGIN, 10**5000, "INVALID_REPLAY_SPEED", id="int-beyond-repr-limit"),
        pytest.param(datetime.max.replace(tzinfo=UTC), 1.0, "TIMESTAMP_OUT_OF_RANGE",
                     id="origin-overflows"),
        # Aware origins whose UTC instant lies outside datetime used to raise a raw
        # OverflowError from astimezone().
        pytest.param(datetime.min.replace(tzinfo=timezone(timedelta(hours=14))), 1.0,
                     "TIMESTAMP_OUT_OF_RANGE", id="min-at-utc-plus-14"),
        pytest.param(datetime.max.replace(tzinfo=timezone(timedelta(hours=-12))), 1.0,
                     "TIMESTAMP_OUT_OF_RANGE", id="max-at-utc-minus-12"),
        pytest.param(ORIGIN, 5e-324, "INVALID_REPLAY_SPEED", id="subnormal-speed-would-hang"),
        pytest.param(None, 1.0, "INVALID_RUN_ORIGIN", id="origin-none"),
        pytest.param("2026-10-15T10:00:00Z", 1.0, "INVALID_RUN_ORIGIN", id="origin-string"),
    ],
)
async def test_bad_config_fails_before_any_submission(
    origin: datetime, speed: object, code: str
) -> None:
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver,
                     ReplayConfig(origin, speed), run_id=RUN_ID, sleep=RecordingSleep())
    assert caught.value.code == code
    assert caught.value.to_dict()["code"] == code
    assert receiver.submissions == []


async def test_default_sleep_replays_in_real_time_at_high_speed() -> None:
    receiver = RecordingEvidenceReceiver()
    scenario = loaded(SMOKE_IN_ROOM, BASE_REPORTS)  # last event at 120 s
    result = await replay(scenario, receiver, ReplayConfig(ORIGIN, 10_000.0), run_id=RUN_ID)
    assert result.status == REPLAY_COMPLETED
    assert [s.event_id for s in receiver.submissions] == [e.event_id for e in scenario.events]


async def test_rejected_event_is_recorded_and_the_run_continues() -> None:
    class RejectingEvidenceReceiver(RecordingEvidenceReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.submissions.append(submission)
            if submission.event_id == "deliver_high_heat_reading":
                return SubmissionResult(SUBMISSION_REJECTED, {"code": "TEST_REJECTION"})
            return ACCEPTED

    result, receiver, _ = await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver=RejectingEvidenceReceiver())
    assert result.status == REPLAY_COMPLETED
    assert len(receiver.submissions) == 4
    assert result.outcomes[1].result == SubmissionResult(SUBMISSION_REJECTED, {"code": "TEST_REJECTION"})


async def test_unexpected_evidence_delivery_failure_stops_the_run_and_is_saved() -> None:
    class FailingEvidenceReceiver(RecordingEvidenceReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            if submission.sequence == 3:
                raise ConnectionError("connect postgresql://incident:s3cret@db/incident failed")
            return await super().submit(submission)

    result, receiver, _ = await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver=FailingEvidenceReceiver())
    assert result.status == REPLAY_FAILED
    assert [o.event_id for o in result.outcomes] == ["deliver_room_smoke_alarm", "deliver_high_heat_reading"]
    assert result.failure == scheduler.ReplayFailure("deliver_camera_smoke_report", 3, "submission", "ConnectionError")
    assert [s.event_id for s in receiver.submissions] == ["deliver_room_smoke_alarm", "deliver_high_heat_reading"]
    exported = json.dumps(dataclasses.asdict(result))
    assert "s3cret" not in exported  # exception messages never reach exported results


def _reorder(events: tuple[Any, ...], order: list[int]) -> tuple[Any, ...]:
    return tuple(events[i] for i in order)


@pytest.mark.parametrize(
    ("order", "code"),
    [
        pytest.param([3, 2, 1, 0], "EVENTS_OUT_OF_ORDER", id="reversed"),
        pytest.param([0, 2, 3], "SEQUENCE_NOT_CONTIGUOUS", id="event-dropped"),
        pytest.param([0, 0, 1, 2, 3], "SEQUENCE_NOT_CONTIGUOUS", id="event-repeated"),
    ],
)
async def test_hand_built_stream_is_checked_before_delivery(order: list[int], code: str) -> None:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    broken = LoadedScenario(clean.context, _reorder(clean.events, order))
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert code in {v["code"] for v in caught.value.detail["violations"]}
    assert receiver.submissions == []


async def test_three_way_tie_keeps_timeline_then_rule_order() -> None:
    base_doc = json.loads(TIED_TIMES_SAMPLE.read_text(encoding="utf-8"))
    base_doc["variants"]["duplicate"] = {"redeliver": [
        {"evidence_id": "smoke_sensor_report", "after_ms": 0},
        {"evidence_id": "high_heat_report", "after_ms": 0},
        {"evidence_id": "smoke_sensor_report", "after_ms": 0},
    ]}
    base = load_scenario_base_json(json.dumps(base_doc))
    instance = generate_variant(base, "duplicate").instance
    scenario = LoadedScenario(tie_scenario("duplicate").context, instance.events)
    _, receiver, sleep = await run(scenario, 1.0)
    assert [(s.event_id, s.received_at[-10:]) for s in receiver.submissions] == [
        ("deliver_smoke_report", "00.500000Z"), ("deliver_smoke_report.repeat_1", "00.500000Z"), ("deliver_smoke_report.repeat_2", "00.500000Z"),
        ("deliver_heat_report", "01.500000Z"), ("deliver_heat_report.repeat_1", "01.500000Z"),
        ("deliver_staff_report", "00.000000Z"),
    ]
    assert sleep.waits == [0.5, 1.0, 58.5]  # one wait per distinct offset, none inside a tie


async def test_origin_microseconds_stay_the_same() -> None:
    origin = datetime(2026, 10, 15, 10, 0, 0, 123456, tzinfo=UTC)
    submissions = build_submissions(
        loaded(SMOKE_IN_ROOM, BASE_REPORTS), ReplayConfig(origin, 1.0), RUN_ID
    )
    assert submissions[0].observed_at == "2026-10-15T10:00:00.123456Z"
    assert submissions[0].received_at == "2026-10-15T10:00:02.123456Z"


async def test_missing_evidence_is_never_submitted() -> None:
    _, receiver, _ = await run(loaded(AIR_HANDLER_FAN_FAULT, "missing"))
    ids = [s.evidence_input.evidence_id for s in receiver.submissions]
    assert "technician_report_of_broken_belt" not in ids
    assert ids == ["ev-ahu-3-fan-fault", "room_temperature_reading", "higher_room_temperature_reading"]


async def test_cancellation_is_not_swallowed() -> None:
    class CancelledEvidenceReceiver(RecordingEvidenceReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver=CancelledEvidenceReceiver())


def test_scheduler_reaches_state_only_through_the_receiver() -> None:
    tree = ast.parse(Path(scheduler.__file__).read_text(encoding="utf-8"))
    imported = {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    project = {m for m in imported if m.startswith("incident_platform")}
    assert project <= {
        "incident_platform.contracts.errors",
        "incident_platform.contracts.strict_json",
        "incident_platform.scenario.catalog",
        "incident_platform.scenario.model",
        "incident_platform.scenario.run",
        "incident_platform.scenario.variants",
    }


# --- review #58: empty streams, pacing failures, labels, slow pacing, cancellation ----


async def test_empty_evidence_stream_is_rejected_before_delivery() -> None:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(LoadedScenario(clean.context, ()), receiver, ReplayConfig(ORIGIN, "unpaced"),
                     run_id=RUN_ID, sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert caught.value.detail["violations"] == [
        {"code": "EMPTY_EVENT_STREAM", "loc": ["events"], "message": "a run must deliver evidence"}
    ]
    assert receiver.submissions == []


class FailingSleep(RecordingSleep):
    def __init__(self, fail_on_call: int) -> None:
        super().__init__()
        self.fail_on_call = fail_on_call

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
        if len(self.waits) == self.fail_on_call:
            raise RuntimeError("timer unavailable")


@pytest.mark.parametrize(("fail_on_call", "delivered_before"), [(1, []), (3, ["deliver_room_smoke_alarm", "deliver_high_heat_reading"])])
async def test_pacing_failure_stops_the_run_before_the_next_delivery(
    fail_on_call: int, delivered_before: list[str]
) -> None:
    scenario = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    receiver = RecordingEvidenceReceiver()
    result = await replay(scenario, receiver, ReplayConfig(ORIGIN, 1.0), run_id=RUN_ID,
                          sleep=FailingSleep(fail_on_call))
    assert result.status == REPLAY_FAILED
    next_event = scenario.events[len(delivered_before)]
    assert result.failure == scheduler.ReplayFailure(
        next_event.event_id, next_event.sequence, "pacing", "RuntimeError"
    )
    assert [s.event_id for s in receiver.submissions] == delivered_before
    assert [o.event_id for o in result.outcomes] == delivered_before


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
async def test_submissions_never_reveal_the_condition(scenario_id: str, condition: str) -> None:
    scenario = loaded(scenario_id, condition)
    _, receiver, _ = await run(scenario)
    for submission in receiver.submissions:
        metadata = {k: v for k, v in dataclasses.asdict(submission).items()
                    if k != "evidence_input"}
        assert set(metadata) == {"run_id", "scenario_id", "scenario_input_id", "event_id",
                                 "sequence", "observed_at", "received_at"}
        assert scenario.context.scenario_instance_id not in json.dumps(metadata)


async def test_very_slow_finite_speed_is_paced_not_rejected() -> None:
    scenario = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    result, _, sleep = await run(scenario, 1e-300)
    assert result.status == REPLAY_COMPLETED
    assert all(math.isfinite(w) for w in sleep.waits)
    assert max(sleep.waits) > 1e300  # Cancel the wait rather than waiting for this timestamp.


async def test_cancelling_a_long_real_wait_delivers_nothing_more() -> None:
    receiver = RecordingEvidenceReceiver()
    task = asyncio.ensure_future(
        replay(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver, ReplayConfig(ORIGIN, 1e-3),
               run_id=RUN_ID)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert receiver.submissions == []


async def test_unpaced_replay_can_stop_when_the_receiver_never_awaits() -> None:
    # Regression: nothing in an unpaced run yielded to the event loop, so the whole
    # stream was delivered before any other task, or a cancellation, could run.
    receiver = RecordingEvidenceReceiver()  # its submit() never awaits
    scenario = loaded(SMOKE_IN_ROOM, "duplicate")
    task = asyncio.ensure_future(
        replay(scenario, receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID)
    )
    while not receiver.submissions:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 0 < len(receiver.submissions) < len(scenario.events)


async def test_stop_from_another_task_lands_in_an_unpaced_run() -> None:
    # Regression: the stop was only seen after the whole unpaced stream was delivered.
    receiver = RecordingEvidenceReceiver()  # its submit() never awaits
    control = ReplayControl()
    scenario = loaded(SMOKE_IN_ROOM, "duplicate")
    task = asyncio.ensure_future(replay(
        scenario, receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID, control=control
    ))
    while not receiver.submissions:
        await asyncio.sleep(0)
    control.request_stop()
    result = await task
    assert result.status == REPLAY_CANCELLED
    assert len(result.outcomes) == len(receiver.submissions) < len(scenario.events)



@pytest.mark.parametrize(("speed", "text"), [
    pytest.param(10**400, "<int of 1329 bits>", id="int-beyond-float-range"),
    pytest.param(-(10**400), "<negative int of 1329 bits>", id="negative-int-keeps-its-sign"),
    pytest.param(10**5000, "<int of 16610 bits>", id="int-beyond-repr-limit"),
    (4, "4"), (2.5, "2.5"), (float("nan"), "nan"), ("fast", "'fast'"), (True, "True"),
])
def test_speed_is_described_without_printing_huge_integers(speed: object, text: str) -> None:
    assert describe_speed(speed) == text


@pytest.mark.parametrize("speed", [1, 1.0, 0.5, 1000])
async def test_valid_numeric_speeds_still_replay(speed: float) -> None:
    result, _, _ = await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS), speed)
    assert result.status == REPLAY_COMPLETED



@pytest.mark.parametrize(
    ("origin", "first_observed", "run_origin"),
    [
        pytest.param(datetime.min.replace(tzinfo=timezone(timedelta(hours=-1))),
                     "0001-01-01T01:00:00.000000Z", "0001-01-01T01:00:00.000000Z",
                     id="min-at-utc-minus-1"),
        pytest.param(datetime.max.replace(tzinfo=timezone(timedelta(hours=12))),
                     "9999-12-31T11:59:59.999999Z", "9999-12-31T11:59:59.999999Z",
                     id="max-at-utc-plus-12"),
    ],
)
async def test_origins_near_the_datetime_limits_still_replay(
    origin: datetime, first_observed: str, run_origin: str
) -> None:
    receiver = RecordingEvidenceReceiver()
    result = await replay(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver,
                          ReplayConfig(origin, "unpaced"), run_id=RUN_ID, sleep=RecordingSleep())
    assert (result.status, result.run_origin) == (REPLAY_COMPLETED, run_origin)
    assert receiver.submissions[0].observed_at == first_observed  # four-digit year everywhere


def test_utc_text_requires_utc() -> None:
    assert utc_text(datetime(1, 1, 1, tzinfo=UTC)) == "0001-01-01T00:00:00.000000Z"
    with pytest.raises(ValueError, match="UTC"):
        utc_text(datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=7))))


# Replay checks unvalidated models and the receiver's replies.


def _first_event_with(**update: object) -> LoadedScenario:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    return LoadedScenario(clean.context, (clean.events[0].model_copy(update=update),)
                          + clean.events[1:])


def _first_evidence_with(**update: object) -> LoadedScenario:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    evidence = clean.events[0].evidence_input.model_copy(update=update)
    return LoadedScenario(
        clean.context,
        (clean.events[0].model_copy(update={"evidence_input": evidence}),) + clean.events[1:],
    )


def _constructed_first_event(**fields: object) -> LoadedScenario:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    values = dict(clean.events[0]) | fields
    return LoadedScenario(
        clean.context, (EvidenceInjectionEvent.model_construct(**values),) + clean.events[1:]
    )


FIRST_EVENT_PATH = ("events", 0)
BYPASS_CASES = [
    # model_copy(update=...) and model_construct() skip validation; replay must not.
    pytest.param(lambda: _first_event_with(event_type="operator_note"), "literal_error",
                 (*FIRST_EVENT_PATH, "event_type"), id="copied-event-type"),
    pytest.param(lambda: _first_event_with(sequence="1"), "int_type", (*FIRST_EVENT_PATH, "sequence"),
                 id="copied-sequence-type"),
    pytest.param(lambda: _first_evidence_with(modality="video"), "literal_error",
                 (*FIRST_EVENT_PATH, "evidence_input", "modality"), id="copied-modality"),
    pytest.param(lambda: _first_evidence_with(quality=None), NULL_NOT_ALLOWED,
                 (*FIRST_EVENT_PATH, "evidence_input", "quality"), id="copied-null-quality"),
    pytest.param(lambda: _first_evidence_with(raw_ref="raw ref with spaces"),
                 "string_pattern_mismatch", (*FIRST_EVENT_PATH, "evidence_input", "raw_ref"),
                 id="copied-raw-ref"),
    pytest.param(lambda: _constructed_first_event(received_offset_ms=-5), "greater_than_equal",
                 (*FIRST_EVENT_PATH, "received_offset_ms"), id="constructed-negative-offset"),
    # A JSON-mode dump turned these into strings that then passed the ID pattern.
    pytest.param(lambda: _first_evidence_with(source_id=b"device-1"), "string_type",
                 (*FIRST_EVENT_PATH, "evidence_input", "source_id"), id="copied-bytes-source-id"),
    pytest.param(lambda: _first_evidence_with(source_id=datetime(2026, 10, 18, 13, 0)),
                 "string_type", (*FIRST_EVENT_PATH, "evidence_input", "source_id"),
                 id="copied-datetime-source-id"),
    pytest.param(lambda: _first_evidence_with(observed_offset_ms=1.0), "int_type",
                 (*FIRST_EVENT_PATH, "evidence_input", "observed_offset_ms"), id="copied-float-offset"),
    # model_copy() accepts unknown keys and model_dump() leaves them out.
    pytest.param(lambda: _first_event_with(unexpected="value"), "extra_forbidden",
                 (*FIRST_EVENT_PATH, "unexpected"), id="copied-extra-event-field"),
    pytest.param(lambda: _first_evidence_with(incident_id="inc-1"), "extra_forbidden",
                 (*FIRST_EVENT_PATH, "evidence_input", "incident_id"), id="copied-extra-evidence-field"),
    pytest.param(lambda: _first_evidence_with(processing_steps=(
        _step_with_extra(),
    )), "extra_forbidden", (*FIRST_EVENT_PATH, "evidence_input", "processing_steps", 0, "trusted"),
                 id="copied-extra-field-in-a-processing_steps-step"),
    # The same step inside a list: model_copy() does not enforce the tuple type, the
    # dump drops the extra attribute and validation turns the list into a tuple.
    pytest.param(lambda: _first_evidence_with(processing_steps=[_step_with_extra()]),
                 "extra_forbidden", (*FIRST_EVENT_PATH, "evidence_input", "processing_steps", 0, "trusted"),
                 id="copied-extra-field-in-a-step-inside-a-list"),
]


def _step_with_extra() -> Any:
    step = loaded(SMOKE_IN_ROOM, BASE_REPORTS).events[0].evidence_input.processing_steps[0]
    return step.model_copy(update={"trusted": True})


@pytest.mark.parametrize(("make", "code", "loc"), BYPASS_CASES)
async def test_unvalidated_models_are_rejected_before_any_submission(
    make: Any, code: str, loc: tuple[str | int, ...]
) -> None:
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    violations = caught.value.detail["violations"]
    assert [(v["code"], tuple(v["loc"])) for v in violations] == [(code, loc)]
    assert receiver.submissions == []


async def test_non_event_in_the_stream_is_rejected() -> None:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    broken = LoadedScenario(clean.context, ({"event_id": "missing_event_fields"},) + clean.events[1:])
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.detail["violations"][0]["code"] == "NOT_AN_EVENT"
    assert receiver.submissions == []


async def test_valid_hand_built_stream_replays_unchanged() -> None:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    rebuilt = LoadedScenario(clean.context, tuple(e.model_copy() for e in clean.events))
    _, receiver, _ = await run(rebuilt)
    assert [s.evidence_input for s in receiver.submissions] == [
        e.evidence_input for e in clean.events
    ]


class ReceiverWithChosenResult(RecordingEvidenceReceiver):
    def __init__(self, result: Any, on_sequence: int = 2) -> None:
        super().__init__()
        self.result = result
        self.on_sequence = on_sequence

    async def submit(self, submission: EvidenceSubmission) -> Any:
        self.submissions.append(submission)
        return self.result if submission.sequence == self.on_sequence else ACCEPTED


@pytest.mark.parametrize(
    "bad_result",
    [
        pytest.param(None, id="none"),
        pytest.param({"status": "accepted", "detail": {}}, id="plain-dict"),
        pytest.param(SubmissionResult("maybe", {}), id="unsupported-status"),
        pytest.param(SubmissionResult(SUBMISSION_REJECTED, ["not", "an", "object"]), id="detail-list"),
        pytest.param(SubmissionResult(SUBMISSION_REJECTED, {"at": datetime(2026, 1, 1)}), id="non-json"),
        pytest.param(SubmissionResult(SUBMISSION_REJECTED, {1: "x"}), id="non-string-key"),
        # Unhashable statuses and read-only mappings used to surface as TypeError.
        pytest.param(SubmissionResult([], {}), id="list-status"),
        pytest.param(SubmissionResult({}, {}), id="dict-status"),
        pytest.param(SubmissionResult(SUBMISSION_ACCEPTED, MappingProxyType({"code": "OK"})),
                     id="read-only-mapping-detail"),
        pytest.param(SubmissionResult(SUBMISSION_REJECTED, {"inner": MappingProxyType({"c": 1})}),
                     id="nested-read-only-mapping"),
    ],
)
async def test_invalid_evidence_delivery_result_fails_the_run(bad_result: Any) -> None:
    receiver = ReceiverWithChosenResult(bad_result, on_sequence=2)
    result = await replay(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver,
                          ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert result.status == REPLAY_FAILED
    assert result.failure == scheduler.ReplayFailure(
        "deliver_high_heat_reading", 2, "submission", "InvalidSubmissionResult"
    )
    assert [o.event_id for o in result.outcomes] == ["deliver_room_smoke_alarm"]
    assert [s.event_id for s in receiver.submissions] == ["deliver_room_smoke_alarm", "deliver_high_heat_reading"]  # nothing after


async def test_saved_log_details_stay_the_same_when_the_writer_changes() -> None:
    shared = {"code": "DUPLICATE_OF", "event": "deliver_room_smoke_alarm"}
    receiver = ReceiverWithChosenResult(SubmissionResult(SUBMISSION_DUPLICATE, shared), on_sequence=2)
    result = await replay(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver,
                          ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    shared["code"] = "TAMPERED"  # the receiver still holds and changes its dict
    assert result.outcomes[1].result.detail == {"code": "DUPLICATE_OF", "event": "deliver_room_smoke_alarm"}
    assert result.outcomes[1].result.detail is not shared


async def test_completed_means_dispatched_not_all_accepted() -> None:
    class ReceiverWithMixedResults(RecordingEvidenceReceiver):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.submissions.append(submission)
            status = {1: "accepted", 2: "rejected", 3: "duplicate"}.get(submission.sequence,
                                                                          "accepted")
            return SubmissionResult(status, {"code": "TEST"} if status == "rejected" else {})

    result, _, _ = await run(loaded(SMOKE_IN_ROOM, BASE_REPORTS), receiver=ReceiverWithMixedResults())
    assert (result.status, result.failure) == (REPLAY_COMPLETED, None)
    assert [o.result.status for o in result.outcomes] == [
        "accepted", "rejected", "duplicate", "accepted"
    ]


async def test_event_holding_a_foreign_object_is_rejected() -> None:
    receiver = RecordingEvidenceReceiver()
    broken = _first_event_with(evidence_input=object())
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    violations = caught.value.detail["violations"]
    assert [(v["code"], v["loc"]) for v in violations] == [
        ("model_type", ["events", 0, "evidence_input"])
    ]
    assert receiver.submissions == []


# --- run context: a hand-built context is checked like a hand-built stream --------


def _with_context(**changes: object) -> LoadedScenario:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    return LoadedScenario(dataclasses.replace(clean.context, **changes), clean.events)


CONTEXT_CASES = [
    pytest.param(lambda: _with_context(scenario_id="fire smoke"), "string_pattern_mismatch",
                 ("context", "scenario_id"), id="malformed-scenario-id"),
    pytest.param(lambda: _with_context(scenario_input_id=""), "string_pattern_mismatch",
                 ("context", "scenario_input_id"), id="empty-version"),
    pytest.param(lambda: _with_context(scenario_input_id=1), "string_type",
                 ("context", "scenario_input_id"), id="non-string-version"),
    pytest.param(lambda: _with_context(evidence_variant="irrelevant"), "literal_error",
                 ("context", "evidence_variant"), id="unknown-condition"),
    pytest.param(lambda: _with_context(evidence_variant="conflicting"), REPLAY_CONTEXT_MISMATCH,
                 ("context", "scenario_instance_id"), id="instance-id-names-another-condition"),
    pytest.param(lambda: _with_context(scenario_instance_id="smoke_in_room.clean.x"),
                 REPLAY_CONTEXT_MISMATCH, ("context", "scenario_instance_id"), id="forged-instance-id"),
    pytest.param(lambda: _with_context(source_path="/home/svc/scenarios/fire/room/reports.json"),
                 REPLAY_CONTEXT_MISMATCH, ("context", "source_path"), id="host-path"),
    pytest.param(lambda: _with_context(source_path="fire/smoke_in_room/reports_with_copies.json"),
                 REPLAY_CONTEXT_MISMATCH, ("context", "source_path"), id="path-of-another-version"),
    pytest.param(lambda: _with_context(source_path="water/room/reports.json"),
                 REPLAY_CONTEXT_MISMATCH, ("context", "source_path"), id="unknown-family-directory"),
]


@pytest.mark.parametrize(("make", "code", "loc"), CONTEXT_CASES)
async def test_invalid_run_context_is_rejected_before_any_submission(
    make: Any, code: str, loc: tuple[str, ...]
) -> None:
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_RUN_CONTEXT"
    violations = caught.value.detail["violations"]
    assert [(v["code"], tuple(v["loc"])) for v in violations] == [(code, loc)]
    assert receiver.submissions == []


async def test_context_that_is_not_a_run_context_is_rejected() -> None:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(LoadedScenario(clean.context.to_dict(), clean.events), receiver,
                     ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.detail["violations"] == [
        {"code": "NOT_A_RUN_CONTEXT", "loc": ["context"], "message": "dict is not a run context"}
    ]
    assert receiver.submissions == []


async def test_consistent_hand_built_context_replays() -> None:
    clean = loaded(AIR_HANDLER_FAN_FAULT, BASE_REPORTS)
    rebuilt = ScenarioRunContext(**clean.context.to_dict())
    result, receiver, _ = await run(LoadedScenario(rebuilt, clean.events))
    assert result.status == REPLAY_COMPLETED
    assert {(s.scenario_id, s.scenario_input_id) for s in receiver.submissions} == {
        (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports")
    }



def _cyclic() -> dict[str, object]:
    value: dict[str, object] = {}
    value["self"] = value
    return value


def _evidence_containing_itself() -> LoadedScenario:
    clean = loaded(SMOKE_IN_ROOM, BASE_REPORTS)
    evidence = clean.events[0].evidence_input.model_copy()
    object.__setattr__(evidence, "processing_steps", (evidence,))
    return LoadedScenario(
        clean.context,
        (clean.events[0].model_copy(update={"evidence_input": evidence}),) + clean.events[1:],
    )


@pytest.mark.parametrize(
    "make",
    [
        # Used to escape replay as a raw PydanticSerializationError or RecursionError.
        pytest.param(lambda: _first_evidence_with(payload=_cyclic()), id="cyclic-payload"),
        pytest.param(lambda: _first_evidence_with(quality=_cyclic()), id="cyclic-quality"),
    ],
)
async def test_cyclic_event_is_a_structured_rejection(make: Any) -> None:
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert caught.value.detail["violations"] == [
        {"code": "NOT_AN_EVENT", "loc": ["events", 0], "message": "event cannot be serialized"}
    ]
    assert receiver.submissions == []



async def test_model_graph_containing_itself_is_rejected_without_recursion() -> None:
    # Used to recurse until RecursionError while searching for unknown attributes.
    receiver = RecordingEvidenceReceiver()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(_evidence_containing_itself(), receiver, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    # The evidence in place of a processing_steps step is checked as a step, so the
    # rejection names the schema rules it breaks rather than a generic code.
    processing_steps = ["events", 0, "evidence_input", "processing_steps"]
    assert [(v["code"], v["loc"]) for v in caught.value.detail["violations"]] == [
        ("missing", [*processing_steps, 0, "operation"]),
        ("missing", [*processing_steps, 0, "producer"]),
        ("too_short", processing_steps),
    ]
    assert receiver.submissions == []
