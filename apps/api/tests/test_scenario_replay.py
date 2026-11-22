"""Deterministic timeline replay into a fake ingestion sink (#37, scheduler part).

The DATA-02 service/API does not exist yet; these tests use injectable fakes, so
they prove scheduling semantics, not production ingestion.
"""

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

from incident_platform.scenario import scheduler
from incident_platform.scenario.loader import load_scenario_base_json
from incident_platform.scenario.model import EvidenceInjectionEvent, EvidenceVariant
from incident_platform.scenario.run import LoadedScenario, ScenarioRunContext, load_scenario_run
from incident_platform.scenario.scheduler import (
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

REPO_SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios"
TIE_FIXTURE = Path(__file__).parent / "fixtures" / "scenario" / "base_minimal.json"
SCENARIO_IDS = ("fire-smoke-room-01", "equipment-ahu-fan-fault-01")
ORIGIN = datetime(2026, 10, 15, 17, 0, tzinfo=timezone(timedelta(hours=7)))
ACCEPTED = SubmissionResult("accepted", {})
RUN_ID = "run-test-0001"


class RecordingSink:
    def __init__(self) -> None:
        self.submissions: list[EvidenceSubmission] = []

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        self.submissions.append(submission)
        return ACCEPTED


class IdempotentSink(RecordingSink):
    """Mimics the DATA-02 idempotency contract: a known evidence ID is a duplicate."""

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        seen = {s.evidence_input.evidence_id for s in self.submissions}
        self.submissions.append(submission)
        if submission.evidence_input.evidence_id in seen:
            return SubmissionResult("duplicate", {})
        return ACCEPTED


class RecordingSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def loaded(scenario_id: str, condition: str) -> LoadedScenario:
    return load_scenario_run(REPO_SCENARIOS, scenario_id, "r1", condition)


def tie_scenario(condition: EvidenceVariant) -> LoadedScenario:
    """S1 fixture: re-delivery and injection share offsets with timeline events."""
    base = load_scenario_base_json(TIE_FIXTURE.read_text(encoding="utf-8"))
    instance = generate_variant(base, condition).instance
    context = ScenarioRunContext(
        instance.scenario_id, instance.scenario_version, instance.scenario_instance_id,
        instance.evidence_variant, "fire/test-fire-base/test-r1.json",
    )
    return LoadedScenario(context, instance.events)


async def run(
    scenario: LoadedScenario, speed: float | str = "unpaced", sink: RecordingSink | None = None
) -> tuple[ReplayResult, RecordingSink, RecordingSleep]:
    sink = sink or RecordingSink()
    sleep = RecordingSleep()
    result = await replay(scenario, sink, ReplayConfig(ORIGIN, speed), run_id=RUN_ID, sleep=sleep)
    return result, sink, sleep


def delivered(sink: RecordingSink) -> list[tuple[str, str]]:
    return [(s.event_id, s.received_at) for s in sink.submissions]


# --- order and determinism -------------------------------------------------------


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
async def test_delivery_follows_the_loaded_stream(scenario_id: str, condition: str) -> None:
    scenario = loaded(scenario_id, condition)
    result, sink, _ = await run(scenario)
    assert [s.event_id for s in sink.submissions] == [e.event_id for e in scenario.events]
    assert [s.sequence for s in sink.submissions] == list(range(1, len(scenario.events) + 1))
    assert all(
        (s.scenario_id, s.scenario_version)
        == (scenario.context.scenario_id, scenario.context.scenario_version)
        for s in sink.submissions
    )
    assert result.status == "completed"
    assert [o.event_id for o in result.outcomes] == [e.event_id for e in scenario.events]


async def test_identical_scenario_and_config_replay_identically() -> None:
    first, first_sink, first_sleep = await run(loaded("fire-smoke-room-01", "duplicate"), 2.0)
    second, second_sink, second_sleep = await run(loaded("fire-smoke-room-01", "duplicate"), 2.0)
    assert first == second
    assert first_sink.submissions == second_sink.submissions
    assert first_sleep.waits == second_sleep.waits


@pytest.mark.parametrize("speed", [0.5, 1, 1.0, 10.0, 1000.0, "unpaced"])
async def test_replay_speed_never_changes_order_or_times(speed: float | str) -> None:
    _, reference, _ = await run(loaded("equipment-ahu-fan-fault-01", "delayed"), 1.0)
    _, sink, _ = await run(loaded("equipment-ahu-fan-fault-01", "delayed"), speed)
    assert sink.submissions == reference.submissions


@pytest.mark.parametrize("speed", [0.5, 1.0, 4.0])
async def test_waits_are_offset_gaps_scaled_by_speed(speed: float) -> None:
    scenario = loaded("fire-smoke-room-01", "clean")
    _, _, sleep = await run(scenario, speed)
    offsets = [0] + [e.received_offset_ms for e in scenario.events]
    gaps = [b - a for a, b in pairwise(offsets) if b > a]
    assert sleep.waits == pytest.approx([gap / 1000 / speed for gap in gaps])
    assert sum(sleep.waits) == pytest.approx(scenario.events[-1].received_offset_ms / 1000 / speed)


async def test_unpaced_replay_never_sleeps() -> None:
    _, sink, sleep = await run(loaded("fire-smoke-room-01", "duplicate"), "unpaced")
    assert sleep.waits == []
    assert len(sink.submissions) == 6


# --- tied, delayed, duplicate and conflicting events -----------------------------


async def test_tied_events_follow_sequence_without_a_wait_between_them() -> None:
    scenario = tie_scenario("duplicate")
    _, sink, sleep = await run(scenario, 1.0)
    assert delivered(sink)[:2] == [
        ("evt-001", "2026-10-15T10:00:00.500000Z"),
        ("evt-001.dup1", "2026-10-15T10:00:00.500000Z"),
    ]
    assert sleep.waits[:2] == [0.5, 1.0]  # 0 → 500 ms, then 500 → 1500 ms; no wait at the tie


async def test_injected_event_tied_with_timeline_event_comes_after_it() -> None:
    _, sink, _ = await run(tie_scenario("conflicting"))
    assert [s.event_id for s in sink.submissions] == [
        "evt-001", "evt-002", "evt-c01", "evt-003"
    ]
    assert sink.submissions[1].received_at == sink.submissions[2].received_at


async def test_delayed_evidence_keeps_observed_time_and_arrives_late() -> None:
    _, sink, _ = await run(loaded("equipment-ahu-fan-fault-01", "delayed"))
    fan = next(s for s in sink.submissions if s.evidence_input.evidence_id == "ev-ahu-3-fan-fault")
    assert (fan.observed_at, fan.received_at) == (
        "2026-10-15T10:00:00.000000Z", "2026-10-15T10:05:01.000000Z"
    )
    later_observed = [s for s in sink.submissions if s.observed_at > fan.observed_at]
    assert [s.event_id for s in sink.submissions].index(fan.event_id) == 2
    assert all(s.observed_at <= s.received_at for s in sink.submissions)
    assert len(later_observed) == 3


async def test_stale_evidence_keeps_an_observed_time_before_the_origin() -> None:
    _, sink, _ = await run(loaded("fire-smoke-room-01", "stale_irrelevant"))
    stale = next(s for s in sink.submissions if s.event_id == "evt-s01")
    assert (stale.observed_at, stale.received_at) == (
        "2026-10-14T10:00:00.000000Z", "2026-10-15T10:00:08.000000Z"
    )


async def test_duplicate_is_submitted_again_and_reported_by_ingestion() -> None:
    result, sink, _ = await run(loaded("fire-smoke-room-01", "duplicate"), sink=IdempotentSink())
    alarms = [s for s in sink.submissions if s.evidence_input.evidence_id == "ev-sd-201-alarm"]
    assert [s.event_id for s in alarms] == ["evt-001", "evt-001.dup1", "evt-001.dup2"]
    assert len({s.evidence_input.identity_content() for s in alarms}) == 1
    assert [(o.event_id, o.result.status) for o in result.outcomes] == [
        ("evt-001", "accepted"), ("evt-001.dup1", "duplicate"), ("evt-002", "accepted"),
        ("evt-003", "accepted"), ("evt-001.dup2", "duplicate"), ("evt-004", "accepted"),
    ]


async def test_conflicting_claims_are_both_submitted_without_annotations() -> None:
    _, sink, _ = await run(loaded("fire-smoke-room-01", "conflicting"))
    ids = {s.evidence_input.evidence_id for s in sink.submissions}
    assert {"ev-report-guard-02-clear", "ev-sd-201-alarm", "ev-cam-2f-03-smoke"} <= ids
    fields = {f.name for f in dataclasses.fields(EvidenceSubmission)}
    assert fields == {"run_id", "scenario_id", "scenario_version", "event_id", "sequence",
                      "observed_at", "received_at", "evidence_input"}


# --- timestamps -----------------------------------------------------------------------


def test_timestamps_are_utc_with_microseconds() -> None:
    submissions = build_submissions(loaded("fire-smoke-room-01", "clean"),
                                    ReplayConfig(ORIGIN, 1.0), RUN_ID)
    assert [(s.observed_at, s.received_at) for s in submissions] == [
        ("2026-10-15T10:00:00.000000Z", "2026-10-15T10:00:02.000000Z"),
        ("2026-10-15T10:00:03.000000Z", "2026-10-15T10:00:05.000000Z"),
        ("2026-10-15T10:00:15.000000Z", "2026-10-15T10:00:20.000000Z"),
        ("2026-10-15T10:01:30.000000Z", "2026-10-15T10:02:00.000000Z"),
    ]


def test_equivalent_origins_in_other_zones_give_identical_submissions() -> None:
    scenario = loaded("fire-smoke-room-01", "delayed")
    utc_origin = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)
    assert build_submissions(scenario, ReplayConfig(ORIGIN, 1.0), RUN_ID) == build_submissions(
        scenario, ReplayConfig(utc_origin, 1.0), RUN_ID
    )


async def test_result_records_the_normalized_origin() -> None:
    result, _, _ = await run(loaded("fire-smoke-room-01", "clean"))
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
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(loaded("fire-smoke-room-01", "clean"), sink,
                     ReplayConfig(origin, speed), run_id=RUN_ID, sleep=RecordingSleep())
    assert caught.value.code == code
    assert caught.value.to_dict()["code"] == code
    assert sink.submissions == []


async def test_default_sleep_replays_in_real_time_at_high_speed() -> None:
    sink = RecordingSink()
    scenario = loaded("fire-smoke-room-01", "clean")  # last event at 120 s
    result = await replay(scenario, sink, ReplayConfig(ORIGIN, 10_000.0), run_id=RUN_ID)
    assert result.status == "completed"
    assert [s.event_id for s in sink.submissions] == [e.event_id for e in scenario.events]


async def test_rejected_event_is_recorded_and_the_run_continues() -> None:
    class RejectingSink(RecordingSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.submissions.append(submission)
            if submission.event_id == "evt-002":
                return SubmissionResult("rejected", {"code": "TEST_REJECTION"})
            return ACCEPTED

    result, sink, _ = await run(loaded("fire-smoke-room-01", "clean"), sink=RejectingSink())
    assert result.status == "completed"
    assert len(sink.submissions) == 4
    assert result.outcomes[1].result == SubmissionResult("rejected", {"code": "TEST_REJECTION"})


async def test_unexpected_sink_failure_stops_and_is_recorded() -> None:
    class FailingSink(RecordingSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            if submission.sequence == 3:
                raise ConnectionError("connect postgresql://incident:s3cret@db/incident failed")
            return await super().submit(submission)

    result, sink, _ = await run(loaded("fire-smoke-room-01", "clean"), sink=FailingSink())
    assert result.status == "failed"
    assert [o.event_id for o in result.outcomes] == ["evt-001", "evt-002"]
    assert result.failure == scheduler.ReplayFailure("evt-003", 3, "submission", "ConnectionError")
    assert [s.event_id for s in sink.submissions] == ["evt-001", "evt-002"]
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
    clean = loaded("fire-smoke-room-01", "clean")
    broken = LoadedScenario(clean.context, _reorder(clean.events, order))
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert code in {v["code"] for v in caught.value.detail["violations"]}
    assert sink.submissions == []


async def test_three_way_tie_keeps_timeline_then_rule_order() -> None:
    base_doc = json.loads(TIE_FIXTURE.read_text(encoding="utf-8"))
    base_doc["variants"]["duplicate"] = {"redeliver": [
        {"evidence_id": "ev-smoke-01", "after_ms": 0},
        {"evidence_id": "ev-heat-01", "after_ms": 0},
        {"evidence_id": "ev-smoke-01", "after_ms": 0},
    ]}
    base = load_scenario_base_json(json.dumps(base_doc))
    instance = generate_variant(base, "duplicate").instance
    scenario = LoadedScenario(tie_scenario("duplicate").context, instance.events)
    _, sink, sleep = await run(scenario, 1.0)
    assert [(s.event_id, s.received_at[-10:]) for s in sink.submissions] == [
        ("evt-001", "00.500000Z"), ("evt-001.dup1", "00.500000Z"), ("evt-001.dup2", "00.500000Z"),
        ("evt-002", "01.500000Z"), ("evt-002.dup1", "01.500000Z"),
        ("evt-003", "00.000000Z"),
    ]
    assert sleep.waits == [0.5, 1.0, 58.5]  # one wait per distinct offset, none inside a tie


async def test_origin_microseconds_are_preserved() -> None:
    origin = datetime(2026, 10, 15, 10, 0, 0, 123456, tzinfo=UTC)
    submissions = build_submissions(
        loaded("fire-smoke-room-01", "clean"), ReplayConfig(origin, 1.0), RUN_ID
    )
    assert submissions[0].observed_at == "2026-10-15T10:00:00.123456Z"
    assert submissions[0].received_at == "2026-10-15T10:00:02.123456Z"


async def test_missing_evidence_is_never_submitted() -> None:
    _, sink, _ = await run(loaded("equipment-ahu-fan-fault-01", "missing"))
    ids = [s.evidence_input.evidence_id for s in sink.submissions]
    assert "ev-report-tech-01" not in ids
    assert ids == ["ev-ahu-3-fan-fault", "ev-ts-301-temp-01", "ev-ts-301-temp-02"]


async def test_cancellation_is_not_swallowed() -> None:
    class CancelledSink(RecordingSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run(loaded("fire-smoke-room-01", "clean"), sink=CancelledSink())


def test_scheduler_reaches_state_only_through_the_sink() -> None:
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


async def test_empty_stream_is_rejected_before_the_sink_is_called() -> None:
    clean = loaded("fire-smoke-room-01", "clean")
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(LoadedScenario(clean.context, ()), sink, ReplayConfig(ORIGIN, "unpaced"),
                     run_id=RUN_ID, sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert caught.value.detail["violations"] == [
        {"code": "EMPTY_EVENT_STREAM", "loc": ["events"], "message": "a run must deliver evidence"}
    ]
    assert sink.submissions == []


class FailingSleep(RecordingSleep):
    def __init__(self, fail_on_call: int) -> None:
        super().__init__()
        self.fail_on_call = fail_on_call

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
        if len(self.waits) == self.fail_on_call:
            raise RuntimeError("timer unavailable")


@pytest.mark.parametrize(("fail_on_call", "delivered_before"), [(1, []), (3, ["evt-001", "evt-002"])])
async def test_pacing_failure_stops_the_run_before_the_next_delivery(
    fail_on_call: int, delivered_before: list[str]
) -> None:
    scenario = loaded("fire-smoke-room-01", "clean")
    sink = RecordingSink()
    result = await replay(scenario, sink, ReplayConfig(ORIGIN, 1.0), run_id=RUN_ID,
                          sleep=FailingSleep(fail_on_call))
    assert result.status == "failed"
    next_event = scenario.events[len(delivered_before)]
    assert result.failure == scheduler.ReplayFailure(
        next_event.event_id, next_event.sequence, "pacing", "RuntimeError"
    )
    assert [s.event_id for s in sink.submissions] == delivered_before
    assert [o.event_id for o in result.outcomes] == delivered_before


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
async def test_submissions_never_reveal_the_condition(scenario_id: str, condition: str) -> None:
    scenario = loaded(scenario_id, condition)
    _, sink, _ = await run(scenario)
    for submission in sink.submissions:
        metadata = {k: v for k, v in dataclasses.asdict(submission).items()
                    if k != "evidence_input"}
        assert set(metadata) == {"run_id", "scenario_id", "scenario_version", "event_id",
                                 "sequence", "observed_at", "received_at"}
        assert scenario.context.scenario_instance_id not in json.dumps(metadata)


async def test_very_slow_finite_speed_is_paced_not_rejected() -> None:
    scenario = loaded("fire-smoke-room-01", "clean")
    result, _, sleep = await run(scenario, 1e-300)
    assert result.status == "completed"
    assert all(math.isfinite(w) for w in sleep.waits)
    assert max(sleep.waits) > 1e300  # unbounded by design; stop it with cancellation


async def test_cancelling_a_long_real_wait_delivers_nothing_more() -> None:
    sink = RecordingSink()
    task = asyncio.ensure_future(
        replay(loaded("fire-smoke-room-01", "clean"), sink, ReplayConfig(ORIGIN, 1e-3),
               run_id=RUN_ID)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sink.submissions == []


async def test_unpaced_replay_with_a_sink_that_never_awaits_can_be_cancelled() -> None:
    # Regression: nothing in an unpaced run yielded to the event loop, so the whole
    # stream was delivered before any other task, or a cancellation, could run.
    sink = RecordingSink()  # its submit() never awaits
    scenario = loaded("fire-smoke-room-01", "duplicate")
    task = asyncio.ensure_future(
        replay(scenario, sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID)
    )
    while not sink.submissions:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 0 < len(sink.submissions) < len(scenario.events)


async def test_stop_from_another_task_lands_in_an_unpaced_run() -> None:
    # Regression: the stop was only seen after the whole unpaced stream was delivered.
    sink = RecordingSink()  # its submit() never awaits
    control = ReplayControl()
    scenario = loaded("fire-smoke-room-01", "duplicate")
    task = asyncio.ensure_future(replay(
        scenario, sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID, control=control
    ))
    while not sink.submissions:
        await asyncio.sleep(0)
    control.request_stop()
    result = await task
    assert result.status == "cancelled"
    assert len(result.outcomes) == len(sink.submissions) < len(scenario.events)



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
    result, _, _ = await run(loaded("fire-smoke-room-01", "clean"), speed)
    assert result.status == "completed"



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
    sink = RecordingSink()
    result = await replay(loaded("fire-smoke-room-01", "clean"), sink,
                          ReplayConfig(origin, "unpaced"), run_id=RUN_ID, sleep=RecordingSleep())
    assert (result.status, result.run_origin) == ("completed", run_origin)
    assert sink.submissions[0].observed_at == first_observed  # four-digit year everywhere


def test_utc_text_requires_utc() -> None:
    assert utc_text(datetime(1, 1, 1, tzinfo=UTC)) == "0001-01-01T00:00:00.000000Z"
    with pytest.raises(ValueError, match="UTC"):
        utc_text(datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=7))))


# --- re-review: unvalidated models and sink results at the replay boundary --------


def _first_event_with(**update: object) -> LoadedScenario:
    clean = loaded("fire-smoke-room-01", "clean")
    return LoadedScenario(clean.context, (clean.events[0].model_copy(update=update),)
                          + clean.events[1:])


def _first_evidence_with(**update: object) -> LoadedScenario:
    clean = loaded("fire-smoke-room-01", "clean")
    evidence = clean.events[0].evidence_input.model_copy(update=update)
    return LoadedScenario(
        clean.context,
        (clean.events[0].model_copy(update={"evidence_input": evidence}),) + clean.events[1:],
    )


def _constructed_first_event(**fields: object) -> LoadedScenario:
    clean = loaded("fire-smoke-room-01", "clean")
    values = dict(clean.events[0]) | fields
    return LoadedScenario(
        clean.context, (EvidenceInjectionEvent.model_construct(**values),) + clean.events[1:]
    )


EV0 = ("events", 0)
BYPASS_CASES = [
    # model_copy(update=...) and model_construct() skip validation; replay must not.
    pytest.param(lambda: _first_event_with(event_type="operator_note"), "literal_error",
                 (*EV0, "event_type"), id="copied-event-type"),
    pytest.param(lambda: _first_event_with(sequence="1"), "int_type", (*EV0, "sequence"),
                 id="copied-sequence-type"),
    pytest.param(lambda: _first_evidence_with(modality="video"), "literal_error",
                 (*EV0, "evidence_input", "modality"), id="copied-modality"),
    pytest.param(lambda: _first_evidence_with(quality=None), "NULL_NOT_ALLOWED",
                 (*EV0, "evidence_input", "quality"), id="copied-null-quality"),
    pytest.param(lambda: _first_evidence_with(raw_ref="raw ref with spaces"),
                 "string_pattern_mismatch", (*EV0, "evidence_input", "raw_ref"),
                 id="copied-raw-ref"),
    pytest.param(lambda: _constructed_first_event(received_offset_ms=-5), "greater_than_equal",
                 (*EV0, "received_offset_ms"), id="constructed-negative-offset"),
    # A JSON-mode dump turned these into strings that then passed the ID pattern.
    pytest.param(lambda: _first_evidence_with(source_id=b"device-1"), "string_type",
                 (*EV0, "evidence_input", "source_id"), id="copied-bytes-source-id"),
    pytest.param(lambda: _first_evidence_with(source_id=datetime(2026, 10, 18, 13, 0)),
                 "string_type", (*EV0, "evidence_input", "source_id"),
                 id="copied-datetime-source-id"),
    pytest.param(lambda: _first_evidence_with(observed_offset_ms=1.0), "int_type",
                 (*EV0, "evidence_input", "observed_offset_ms"), id="copied-float-offset"),
    # model_copy() accepts unknown keys and model_dump() omits them.
    pytest.param(lambda: _first_event_with(unexpected="value"), "extra_forbidden",
                 (*EV0, "unexpected"), id="copied-extra-event-field"),
    pytest.param(lambda: _first_evidence_with(incident_id="inc-1"), "extra_forbidden",
                 (*EV0, "evidence_input", "incident_id"), id="copied-extra-evidence-field"),
    pytest.param(lambda: _first_evidence_with(provenance=(
        _step_with_extra(),
    )), "extra_forbidden", (*EV0, "evidence_input", "provenance", 0, "trusted"),
                 id="copied-extra-field-in-a-provenance-step"),
    # The same step inside a list: model_copy() does not enforce the tuple type, the
    # dump drops the extra attribute and validation turns the list into a tuple.
    pytest.param(lambda: _first_evidence_with(provenance=[_step_with_extra()]),
                 "extra_forbidden", (*EV0, "evidence_input", "provenance", 0, "trusted"),
                 id="copied-extra-field-in-a-step-inside-a-list"),
]


def _step_with_extra() -> Any:
    step = loaded("fire-smoke-room-01", "clean").events[0].evidence_input.provenance[0]
    return step.model_copy(update={"trusted": True})


@pytest.mark.parametrize(("make", "code", "loc"), BYPASS_CASES)
async def test_unvalidated_models_are_rejected_before_any_submission(
    make: Any, code: str, loc: tuple[str | int, ...]
) -> None:
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    violations = caught.value.detail["violations"]
    assert [(v["code"], tuple(v["loc"])) for v in violations] == [(code, loc)]
    assert sink.submissions == []


async def test_non_event_in_the_stream_is_rejected() -> None:
    clean = loaded("fire-smoke-room-01", "clean")
    broken = LoadedScenario(clean.context, ({"event_id": "evt-x"},) + clean.events[1:])
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.detail["violations"][0]["code"] == "NOT_AN_EVENT"
    assert sink.submissions == []


async def test_valid_hand_built_stream_replays_unchanged() -> None:
    clean = loaded("fire-smoke-room-01", "clean")
    rebuilt = LoadedScenario(clean.context, tuple(e.model_copy() for e in clean.events))
    _, sink, _ = await run(rebuilt)
    assert [s.evidence_input for s in sink.submissions] == [
        e.evidence_input for e in clean.events
    ]


class ReturningSink(RecordingSink):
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
        pytest.param(SubmissionResult("rejected", ["not", "an", "object"]), id="detail-list"),
        pytest.param(SubmissionResult("rejected", {"at": datetime(2026, 1, 1)}), id="non-json"),
        pytest.param(SubmissionResult("rejected", {1: "x"}), id="non-string-key"),
        # Unhashable statuses and read-only mappings used to surface as TypeError.
        pytest.param(SubmissionResult([], {}), id="list-status"),
        pytest.param(SubmissionResult({}, {}), id="dict-status"),
        pytest.param(SubmissionResult("accepted", MappingProxyType({"code": "OK"})),
                     id="read-only-mapping-detail"),
        pytest.param(SubmissionResult("rejected", {"inner": MappingProxyType({"c": 1})}),
                     id="nested-read-only-mapping"),
    ],
)
async def test_malformed_sink_result_fails_the_run(bad_result: Any) -> None:
    sink = ReturningSink(bad_result, on_sequence=2)
    result = await replay(loaded("fire-smoke-room-01", "clean"), sink,
                          ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert result.status == "failed"
    assert result.failure == scheduler.ReplayFailure(
        "evt-002", 2, "submission", "InvalidSubmissionResult"
    )
    assert [o.event_id for o in result.outcomes] == ["evt-001"]
    assert [s.event_id for s in sink.submissions] == ["evt-001", "evt-002"]  # nothing after


async def test_recorded_detail_is_a_snapshot_of_the_sink_result() -> None:
    shared = {"code": "DUPLICATE_OF", "event": "evt-001"}
    sink = ReturningSink(SubmissionResult("duplicate", shared), on_sequence=2)
    result = await replay(loaded("fire-smoke-room-01", "clean"), sink,
                          ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    shared["code"] = "TAMPERED"  # the sink still holds and changes its dict
    assert result.outcomes[1].result.detail == {"code": "DUPLICATE_OF", "event": "evt-001"}
    assert result.outcomes[1].result.detail is not shared


async def test_completed_means_dispatched_not_all_accepted() -> None:
    class MixedSink(RecordingSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            self.submissions.append(submission)
            status = {1: "accepted", 2: "rejected", 3: "duplicate"}.get(submission.sequence,
                                                                          "accepted")
            return SubmissionResult(status, {"code": "TEST"} if status == "rejected" else {})

    result, _, _ = await run(loaded("fire-smoke-room-01", "clean"), sink=MixedSink())
    assert (result.status, result.failure) == ("completed", None)
    assert [o.result.status for o in result.outcomes] == [
        "accepted", "rejected", "duplicate", "accepted"
    ]


async def test_event_holding_a_foreign_object_is_rejected() -> None:
    sink = RecordingSink()
    broken = _first_event_with(evidence_input=object())
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(broken, sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    violations = caught.value.detail["violations"]
    assert [(v["code"], v["loc"]) for v in violations] == [
        ("model_type", ["events", 0, "evidence_input"])
    ]
    assert sink.submissions == []


# --- run context: a hand-built context is checked like a hand-built stream --------


def _with_context(**changes: object) -> LoadedScenario:
    clean = loaded("fire-smoke-room-01", "clean")
    return LoadedScenario(dataclasses.replace(clean.context, **changes), clean.events)


CONTEXT_CASES = [
    pytest.param(lambda: _with_context(scenario_id="fire smoke"), "string_pattern_mismatch",
                 ("context", "scenario_id"), id="malformed-scenario-id"),
    pytest.param(lambda: _with_context(scenario_version=""), "string_pattern_mismatch",
                 ("context", "scenario_version"), id="empty-version"),
    pytest.param(lambda: _with_context(scenario_version=1), "string_type",
                 ("context", "scenario_version"), id="non-string-version"),
    pytest.param(lambda: _with_context(evidence_variant="irrelevant"), "literal_error",
                 ("context", "evidence_variant"), id="unknown-condition"),
    pytest.param(lambda: _with_context(evidence_variant="conflicting"), "CONTEXT_MISMATCH",
                 ("context", "scenario_instance_id"), id="instance-id-names-another-condition"),
    pytest.param(lambda: _with_context(scenario_instance_id="fire-smoke-room-01.clean.x"),
                 "CONTEXT_MISMATCH", ("context", "scenario_instance_id"), id="forged-instance-id"),
    pytest.param(lambda: _with_context(source_path="/home/svc/scenarios/fire/x/r1.json"),
                 "CONTEXT_MISMATCH", ("context", "source_path"), id="host-path"),
    pytest.param(lambda: _with_context(source_path="fire/fire-smoke-room-01/r2.json"),
                 "CONTEXT_MISMATCH", ("context", "source_path"), id="path-of-another-version"),
    pytest.param(lambda: _with_context(source_path="water/fire-smoke-room-01/r1.json"),
                 "CONTEXT_MISMATCH", ("context", "source_path"), id="unknown-family-directory"),
]


@pytest.mark.parametrize(("make", "code", "loc"), CONTEXT_CASES)
async def test_invalid_run_context_is_rejected_before_any_submission(
    make: Any, code: str, loc: tuple[str, ...]
) -> None:
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_RUN_CONTEXT"
    violations = caught.value.detail["violations"]
    assert [(v["code"], tuple(v["loc"])) for v in violations] == [(code, loc)]
    assert sink.submissions == []


async def test_context_that_is_not_a_run_context_is_rejected() -> None:
    clean = loaded("fire-smoke-room-01", "clean")
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(LoadedScenario(clean.context.to_dict(), clean.events), sink,
                     ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.detail["violations"] == [
        {"code": "NOT_A_RUN_CONTEXT", "loc": ["context"], "message": "dict is not a run context"}
    ]
    assert sink.submissions == []


async def test_consistent_hand_built_context_replays() -> None:
    clean = loaded("equipment-ahu-fan-fault-01", "clean")
    rebuilt = ScenarioRunContext(**clean.context.to_dict())
    result, sink, _ = await run(LoadedScenario(rebuilt, clean.events))
    assert result.status == "completed"
    assert {(s.scenario_id, s.scenario_version) for s in sink.submissions} == {
        ("equipment-ahu-fan-fault-01", "r1")
    }



def _cyclic() -> dict[str, object]:
    value: dict[str, object] = {}
    value["self"] = value
    return value


def _evidence_containing_itself() -> LoadedScenario:
    clean = loaded("fire-smoke-room-01", "clean")
    evidence = clean.events[0].evidence_input.model_copy()
    object.__setattr__(evidence, "provenance", (evidence,))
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
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(make(), sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    assert caught.value.detail["violations"] == [
        {"code": "NOT_AN_EVENT", "loc": ["events", 0], "message": "event cannot be serialized"}
    ]
    assert sink.submissions == []



async def test_model_graph_containing_itself_is_rejected_without_recursion() -> None:
    # Used to recurse until RecursionError while searching for unknown attributes.
    sink = RecordingSink()
    with pytest.raises(ReplayPreflightError) as caught:
        await replay(_evidence_containing_itself(), sink, ReplayConfig(ORIGIN, "unpaced"), run_id=RUN_ID,
                     sleep=RecordingSleep())
    assert caught.value.code == "INVALID_EVENT_STREAM"
    # The evidence in place of a provenance step is checked as a step, so the
    # rejection names the schema rules it breaks rather than a generic code.
    provenance = ["events", 0, "evidence_input", "provenance"]
    assert [(v["code"], v["loc"]) for v in caught.value.detail["violations"]] == [
        ("missing", [*provenance, 0, "operation"]),
        ("missing", [*provenance, 0, "producer"]),
        ("too_short", provenance),
    ]
    assert sink.submissions == []
