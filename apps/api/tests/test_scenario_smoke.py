"""Scenario runner smoke suite: 12 family × condition runs and run records (#38).

`ReferenceIngestionSink` is an in-memory stand-in for DATA-02 (#35): it keeps one
canonical record per evidence ID, as the ingestion contract requires. These tests
prove the runner's behaviour; production ingestion is verified once #35 exists.
"""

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
from typing import Any

import pytest

from incident_platform.scenario import runner
from incident_platform.scenario.catalog import load_seed_catalog
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.runner import (
    CatalogSource,
    RunRequest,
    ScenarioRunRecord,
    run_scenario,
)
from incident_platform.scenario.scheduler import (
    EvidenceSubmission,
    ReplayConfig,
    ReplayControl,
    SubmissionResult,
)
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

REPO_SCENARIOS = Path(__file__).resolve().parents[3] / "scenarios"
SCENARIO_IDS = ("fire-smoke-room-01", "equipment-ahu-fan-fault-01")
CELLS = [(scenario_id, c) for scenario_id in SCENARIO_IDS for c in EVIDENCE_VARIANTS]
ORIGIN = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)
UNPACED = ReplayConfig(ORIGIN, "unpaced")


@dataclass(frozen=True)
class CanonicalRecord:
    evidence_id: str
    content: str
    run_id: str
    event_id: str
    received_at: str


class ReferenceIngestionSink:
    """One canonical record per evidence ID; a repeat is a duplicate, a clash rejected."""

    def __init__(self) -> None:
        self.canonical: dict[str, CanonicalRecord] = {}
        self.submissions: list[EvidenceSubmission] = []

    async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
        self.submissions.append(submission)
        evidence = submission.evidence_input
        content = evidence.identity_content()
        known = self.canonical.get(evidence.evidence_id)
        if known is None:
            self.canonical[evidence.evidence_id] = CanonicalRecord(
                evidence.evidence_id, content, submission.run_id, submission.event_id,
                submission.received_at,
            )
            return SubmissionResult("accepted", {})
        if known.content == content:
            return SubmissionResult("duplicate", {"canonical_event_id": known.event_id})
        return SubmissionResult("rejected", {"code": "EVIDENCE_ID_CONFLICT"})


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
    version: str = "r1",
    sink: Any = None,
    config: ReplayConfig = UNPACED,
    control: ReplayControl | None = None,
    catalog: CatalogSource = REPO_SCENARIOS,
    run_id: str = "run-0001",
) -> tuple[ScenarioRunRecord, ReferenceIngestionSink]:
    sink = sink if sink is not None else ReferenceIngestionSink()
    record = await run_scenario(
        catalog, RunRequest(scenario_id, version, condition), sink, config,
        control=control, sleep=no_sleep, clock=fixed_clock(), monotonic=fixed_monotonic(),
        new_run_id=lambda: run_id,
    )
    return record, sink


# --- the 12-cell smoke matrix --------------------------------------------------------


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
async def test_cell_runs_end_to_end_with_full_metadata(scenario_id: str, condition: str) -> None:
    record, _ = await run(scenario_id, condition)
    loaded = load_scenario_run(REPO_SCENARIOS, scenario_id, "r1", condition)

    assert (record.run_id, record.scenario_id, record.scenario_version) == (
        "run-0001", scenario_id, "r1"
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
    assert record.execution_status == "completed"
    assert (record.failure_class, record.failure_details) == (None, None)
    assert record.planned_event_count == len(loaded.events)
    assert [o.event_id for o in record.outcomes] == [e.event_id for e in loaded.events]


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
async def test_cell_creates_one_canonical_record_per_evidence(
    scenario_id: str, condition: str
) -> None:
    record, sink = await run(scenario_id, condition)
    delivered_ids = [s.evidence_input.evidence_id for s in sink.submissions]
    assert sorted(sink.canonical) == sorted(set(delivered_ids))
    statuses = [o.result.status for o in record.outcomes]
    assert statuses.count("accepted") == len(set(delivered_ids))
    assert statuses.count("duplicate") == len(delivered_ids) - len(set(delivered_ids))
    assert "rejected" not in statuses
    if condition == "duplicate":
        assert statuses.count("duplicate") >= 1


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
async def test_cell_records_are_traceable_to_the_run(scenario_id: str, condition: str) -> None:
    record, sink = await run(scenario_id, condition, run_id="run-trace")
    for canonical in sink.canonical.values():
        assert canonical.run_id == "run-trace"
    for submission in sink.submissions:
        assert submission.run_id == "run-trace"
        assert (submission.scenario_id, submission.scenario_version) == (
            record.scenario_id, record.scenario_version
        )
        assert submission.observed_at <= submission.received_at


@pytest.mark.parametrize(("scenario_id", "condition"), CELLS)
async def test_repeated_runs_preserve_order_and_results(scenario_id: str, condition: str) -> None:
    first, first_sink = await run(scenario_id, condition)
    second, second_sink = await run(scenario_id, condition)
    assert first == second
    assert first_sink.submissions == second_sink.submissions


async def test_record_exports_as_json() -> None:
    record, _ = await run("fire-smoke-room-01", "duplicate")
    exported = json.loads(json.dumps(record.to_dict()))
    assert exported["run_id"] == "run-0001"
    assert exported["outcomes"][1] == {
        "event_id": "evt-001.dup1", "sequence": 2,
        "result": {"status": "duplicate", "detail": {"canonical_event_id": "evt-001"}},
    }


async def test_replay_speed_is_recorded_and_does_not_change_the_run() -> None:
    paced, _ = await run("equipment-ahu-fan-fault-01", "delayed", config=ReplayConfig(ORIGIN, 4))
    unpaced, _ = await run("equipment-ahu-fan-fault-01", "delayed")
    assert paced.replay_speed == "4"
    assert paced.outcomes == unpaced.outcomes


# --- structured invalid-input failures -----------------------------------------------


@pytest.mark.parametrize(
    ("scenario_id", "version", "condition", "code"),
    [
        pytest.param("fire-smoke-room-01", "r1", "irrelevant", "UNKNOWN_EVIDENCE_VARIANT",
                     id="unknown-condition"),
        pytest.param("fire-smoke-room-01", "r9", "clean", "SCENARIO_NOT_FOUND",
                     id="unknown-version"),
        pytest.param("no-such-scenario", "r1", "clean", "SCENARIO_NOT_FOUND", id="unknown-id"),
    ],
)
async def test_bad_request_yields_a_failed_record(
    scenario_id: str, version: str, condition: str, code: str
) -> None:
    record, sink = await run(scenario_id, condition, version=version)
    assert record.execution_status == "failed"
    assert record.failure_details is not None
    assert (record.failure_class, record.failure_details["code"]) == ("load_rejected", code)
    assert (record.scenario_id, record.scenario_version, record.evidence_variant) == (
        scenario_id, version, condition
    )
    assert (record.scenario_instance_id, record.source_path, record.planned_event_count) == (
        None, None, None
    )
    assert record.outcomes == ()
    assert sink.submissions == []
    assert record.started_at and record.finished_at


async def test_invalid_catalog_yields_a_failed_record(tmp_path: Path) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(REPO_SCENARIOS, root)
    (root / "fire/notes.txt").write_text("draft", encoding="utf-8")
    record, sink = await run("equipment-ahu-fan-fault-01", "clean", catalog=root)
    assert record.failure_class == "load_rejected" and record.failure_details is not None
    problems: Any = record.failure_details["problems"]
    assert problems == [{"path": "fire/notes.txt", "code": "UNEXPECTED_FILE", "detail": {}}]
    assert sink.submissions == []


async def test_bad_replay_config_yields_a_preflight_failure() -> None:
    naive = ReplayConfig(datetime(2026, 10, 15, 10, 0), 1.0)
    record, sink = await run("fire-smoke-room-01", "clean", config=naive)
    assert record.failure_details is not None
    assert (record.failure_class, record.failure_details["code"]) == (
        "preflight_rejected", "NAIVE_RUN_ORIGIN"
    )
    assert record.run_origin == "2026-10-15T10:00:00"  # recorded as given
    assert record.scenario_instance_id == "fire-smoke-room-01.clean"
    assert sink.submissions == []


async def test_ingestion_failure_is_recorded_with_partial_outcomes() -> None:
    class FailingSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            if submission.sequence == 3:
                raise TimeoutError("ingestion timed out")
            return await super().submit(submission)

    record, _ = await run("fire-smoke-room-01", "clean", sink=FailingSink())
    assert record.execution_status == "failed"
    assert record.failure_class == "ingestion_error"
    assert record.failure_details == {"event_id": "evt-003", "sequence": 3,
                                     "error_type": "TimeoutError"}
    assert [o.event_id for o in record.outcomes] == ["evt-001", "evt-002"]


async def test_id_clash_is_a_structured_rejection_not_a_second_record() -> None:
    sink = ReferenceIngestionSink()
    await run("fire-smoke-room-01", "clean", sink=sink)
    clashing = ReferenceIngestionSink()
    clashing.canonical = {
        k: CanonicalRecord(v.evidence_id, "other content", v.run_id, v.event_id, v.received_at)
        for k, v in sink.canonical.items()
    }
    record, _ = await run("fire-smoke-room-01", "clean", sink=clashing)
    assert {o.result.status for o in record.outcomes} == {"rejected"}
    assert len(clashing.canonical) == len(sink.canonical)


# --- stop control ------------------------------------------------------------------


async def test_stop_before_start_cancels_without_delivery() -> None:
    control = ReplayControl()
    control.request_stop()
    record, sink = await run("fire-smoke-room-01", "clean", control=control)
    assert (record.execution_status, record.stop_requested) == ("cancelled", True)
    assert (record.failure_class, record.failure_details) == (
        "stopped", {"delivered_event_count": 0}
    )
    assert record.outcomes == ()
    assert sink.submissions == []


async def test_stop_between_events_keeps_what_was_delivered() -> None:
    control = ReplayControl()

    class StoppingSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            result = await super().submit(submission)
            if submission.sequence == 2:
                control.request_stop()
            return result

    record, sink = await run("fire-smoke-room-01", "clean", sink=StoppingSink(), control=control,
                             config=ReplayConfig(ORIGIN, 1.0))
    assert record.execution_status == "cancelled"
    assert [o.event_id for o in record.outcomes] == ["evt-001", "evt-002"]
    assert len(sink.submissions) == 2


async def test_stop_interrupts_a_long_real_wait() -> None:
    control = ReplayControl()
    sink = ReferenceIngestionSink()
    # Real time: the first wait is 2 s; the stop arrives after 50 ms.
    asyncio.get_running_loop().call_later(0.05, control.request_stop)
    record = await asyncio.wait_for(
        run_scenario(
            REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"), sink,
            ReplayConfig(ORIGIN, 1.0), control=control,
        ),
        timeout=1.5,
    )
    assert record.execution_status == "cancelled"
    assert sink.submissions == []
    assert record.duration_ms < 1500


async def test_stop_between_events_records_how_far_the_run_got() -> None:
    control = ReplayControl()

    class StoppingSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            result = await super().submit(submission)
            if submission.sequence == 3:
                control.request_stop()
            return result

    record, _ = await run("equipment-ahu-fan-fault-01", "clean", sink=StoppingSink(),
                          control=control)
    assert (record.failure_class, record.failure_details) == (
        "stopped", {"delivered_event_count": 3}
    )
    assert record.planned_event_count == 4


async def test_stop_after_the_last_event_leaves_the_run_completed() -> None:
    control = ReplayControl()

    class LateStopSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            result = await super().submit(submission)
            if submission.sequence == 4:
                control.request_stop()
            return result

    record, _ = await run("fire-smoke-room-01", "clean", sink=LateStopSink(), control=control)
    assert (record.execution_status, record.stop_requested) == ("completed", True)
    assert (record.failure_class, record.failure_details) == (None, None)
    assert len(record.outcomes) == record.planned_event_count == 4


async def test_unreadable_catalog_still_yields_a_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(self: Path) -> bytes:
        raise PermissionError(f"access denied: {self}")

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    record, sink = await run("fire-smoke-room-01", "clean")
    assert (record.execution_status, record.failure_class) == ("failed", "load_error")
    assert record.failure_details == {"error_type": "PermissionError"}
    assert sink.submissions == []


@pytest.mark.parametrize(
    "make_record",
    [
        pytest.param(lambda: run("fire-smoke-room-01", "irrelevant"), id="load-rejected"),
        pytest.param(
            lambda: run("fire-smoke-room-01", "clean",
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
    record, _ = await run("fire-smoke-room-01", "clean")
    run_record_names = {  # B1–B4 experiment contract §5.3
        "run_id", "scenario_id", "scenario_version", "scenario_instance_id",
        "evidence_variant", "started_at", "finished_at", "duration_ms", "execution_status",
        "failure_class", "failure_details",
    }
    assert run_record_names <= set(record.to_dict())


async def test_task_cancellation_propagates() -> None:
    class CancellingSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run("fire-smoke-room-01", "clean", sink=CancellingSink())


async def test_default_sources_give_unique_run_ids_and_aware_times() -> None:
    sink = ReferenceIngestionSink()
    request = RunRequest("fire-smoke-room-01", "r1", "clean")
    first = await run_scenario(REPO_SCENARIOS, request, sink, UNPACED)
    second = await run_scenario(REPO_SCENARIOS, request, ReferenceIngestionSink(), UNPACED)
    assert first.run_id != second.run_id
    assert first.started_at.endswith("Z") and first.finished_at >= first.started_at
    assert first.duration_ms >= 0


async def test_naive_clock_is_a_programming_error() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        await run_scenario(
            REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"),
            ReferenceIngestionSink(), UNPACED, clock=lambda: datetime(2026, 1, 1),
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
@pytest.mark.parametrize(("fail_on_call", "delivered"), [(1, []), (2, ["evt-001"])])
async def test_failed_wait_yields_a_pacing_record_and_no_later_delivery(
    with_control: bool, fail_on_call: int, delivered: list[str]
) -> None:
    sink = ReferenceIngestionSink()
    record = await run_scenario(
        REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"), sink,
        ReplayConfig(ORIGIN, 1.0), control=ReplayControl() if with_control else None,
        sleep=FailingSleep(fail_on_call), clock=fixed_clock(), monotonic=fixed_monotonic(),
        new_run_id=lambda: "run-pacing",
    )
    next_event = ["evt-001", "evt-002"][len(delivered)]
    assert (record.execution_status, record.failure_class) == ("failed", "pacing_error")
    assert record.failure_details == {
        "event_id": next_event, "sequence": len(delivered) + 1, "error_type": "RuntimeError",
    }
    assert [s.event_id for s in sink.submissions] == delivered
    assert [o.event_id for o in record.outcomes] == delivered


async def test_controlled_wait_leaves_no_unretrieved_task_exception() -> None:
    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        await run_scenario(
            REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"),
            ReferenceIngestionSink(), ReplayConfig(ORIGIN, 1.0), control=ReplayControl(),
            sleep=FailingSleep(1),
        )
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert reported == []


async def test_cancelling_during_a_controlled_wait_cleans_up_its_tasks() -> None:
    sink = ReferenceIngestionSink()
    before = asyncio.all_tasks()
    task = asyncio.ensure_future(run_scenario(
        REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"), sink,
        ReplayConfig(ORIGIN, 1e-3), control=ReplayControl(),
    ))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before  # no sleeper or stop-waiter left behind
    assert sink.submissions == []


async def test_exported_records_carry_no_host_paths(tmp_path: Path) -> None:
    record, _ = await run("fire-smoke-room-01", "clean", catalog=tmp_path / "missing-catalog")
    exported = json.dumps(record.to_dict())
    assert record.failure_class == "load_rejected"
    assert record.failure_details == {
        "problems": [{"path": ".", "code": "CATALOG_ROOT_NOT_FOUND", "detail": {}}]
    }
    assert str(tmp_path) not in exported and tmp_path.as_posix() not in exported


async def test_concurrent_runs_on_a_shared_sink_stay_isolated() -> None:
    sink = ReferenceIngestionSink()
    fire_stop = ReplayControl()

    async def stop_fire_after_two() -> None:
        while len([s for s in sink.submissions if s.run_id == "run-fire"]) < 2:
            await asyncio.sleep(0)
        fire_stop.request_stop()

    async def yielding_sleep(_: float) -> None:
        await asyncio.sleep(0)  # interleave the two runs

    def start(scenario_id: str, run_id: str, control: ReplayControl) -> Any:
        return run_scenario(
            REPO_SCENARIOS, RunRequest(scenario_id, "r1", "clean"), sink,
            ReplayConfig(ORIGIN, 1.0), control=control, sleep=yielding_sleep,
            new_run_id=lambda: run_id,
        )

    fire, equipment, _ = await asyncio.gather(
        start("fire-smoke-room-01", "run-fire", fire_stop),
        start("equipment-ahu-fan-fault-01", "run-equipment", ReplayControl()),
        stop_fire_after_two(),
    )
    assert (fire.execution_status, len(fire.outcomes)) == ("cancelled", 2)
    assert (equipment.execution_status, len(equipment.outcomes)) == ("completed", 4)
    for record in (fire, equipment):
        own = [s for s in sink.submissions if s.run_id == record.run_id]
        assert [s.event_id for s in own] == [o.event_id for o in record.outcomes]
        assert {s.scenario_id for s in own} == {record.scenario_id}


async def test_same_scenario_twice_concurrently_keeps_each_run_ordered() -> None:
    # This pre-DATA reference sink is intentionally process-global. Run-scoped
    # canonical registration is covered at the real DATA-02 service boundary; this
    # scheduler test asserts only per-run ordering and tagging.
    sink = ReferenceIngestionSink()

    async def yielding_sleep(_: float) -> None:
        await asyncio.sleep(0)

    first, second = await asyncio.gather(*(
        run_scenario(
            REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "duplicate"), sink,
            ReplayConfig(ORIGIN, 1.0), sleep=yielding_sleep, new_run_id=lambda r=run_id: r,
        )
        for run_id in ("run-a", "run-b")
    ))
    loaded = load_scenario_run(REPO_SCENARIOS, "fire-smoke-room-01", "r1", "duplicate")
    for record in (first, second):
        own = [s.event_id for s in sink.submissions if s.run_id == record.run_id]
        assert own == [e.event_id for e in loaded.events]
        assert record.execution_status == "completed"


@pytest.mark.parametrize(
    ("speed", "recorded"),
    [
        pytest.param(10**400, "<int of 1329 bits>", id="int-beyond-float-range"),
        pytest.param(10**5000, "<int of 16610 bits>", id="int-beyond-repr-limit"),
    ],
)
async def test_huge_integer_speed_yields_a_failed_record(speed: int, recorded: str) -> None:
    # Regression: a raw OverflowError escaped run_scenario and no record was written.
    record, sink = await run("fire-smoke-room-01", "clean", config=ReplayConfig(ORIGIN, speed))
    assert (record.execution_status, record.failure_class) == ("failed", "preflight_rejected")
    assert record.failure_details == {"code": "INVALID_REPLAY_SPEED", "detail": {"speed": recorded}}
    assert record.replay_speed == recorded
    assert sink.submissions == []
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
    record, sink = await run("fire-smoke-room-01", "clean", config=ReplayConfig(origin, 1.0))
    assert (record.execution_status, record.failure_class) == ("failed", "preflight_rejected")
    assert record.failure_details == {
        "code": "TIMESTAMP_OUT_OF_RANGE", "detail": {"run_origin": origin.isoformat()},
    }
    assert record.run_origin == origin.isoformat()  # recorded as given, not normalized
    assert sink.submissions == []
    json.dumps(record.to_dict())


async def test_origin_near_the_datetime_limit_is_recorded_in_utc() -> None:
    origin = datetime.min.replace(tzinfo=timezone(timedelta(hours=-1)))
    record, sink = await run("fire-smoke-room-01", "clean", config=ReplayConfig(origin, 1.0))
    assert record.execution_status == "completed"
    assert record.run_origin == "0001-01-01T01:00:00.000000Z"
    assert sink.submissions[0].observed_at == "0001-01-01T01:00:00.000000Z"


async def test_malformed_sink_result_yields_an_ingestion_failure_record() -> None:
    class MalformedSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> Any:
            await super().submit(submission)
            return None if submission.sequence == 2 else SubmissionResult("accepted", {})

    record, sink = await run("fire-smoke-room-01", "clean", sink=MalformedSink())
    assert (record.execution_status, record.failure_class) == ("failed", "ingestion_error")
    assert record.failure_details == {
        "event_id": "evt-002", "sequence": 2, "error_type": "InvalidSubmissionResult",
    }
    assert [o.event_id for o in record.outcomes] == ["evt-001"]
    assert len(sink.submissions) == 2


async def test_record_outcomes_do_not_follow_later_changes_by_the_sink() -> None:
    returned: list[dict[str, object]] = []

    class RememberingSink(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            detail: dict[str, object] = {"code": "STORED", "event": submission.event_id}
            returned.append(detail)
            await super().submit(submission)
            return SubmissionResult("accepted", detail)

    record, _ = await run("equipment-ahu-fan-fault-01", "clean", sink=RememberingSink())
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
    record, sink = await run("fire-smoke-room-01", "clean", config=ReplayConfig(origin, 1.0))
    assert (record.execution_status, record.failure_class) == ("failed", "preflight_rejected")
    assert record.failure_details == {
        "code": "INVALID_RUN_ORIGIN", "detail": {"run_origin_type": type(origin).__name__},
    }
    assert record.run_origin == recorded
    assert sink.submissions == []
    json.dumps(record.to_dict())


async def test_request_fields_of_the_wrong_type_are_rejected_before_loading() -> None:
    # Regression: object() reached the loader's rejection detail and the record,
    # which then failed to export as JSON.
    sink = ReferenceIngestionSink()
    record = await run_scenario(
        REPO_SCENARIOS, RunRequest("fire-smoke-room-01", 1, object()), sink, UNPACED,
        clock=fixed_clock(), monotonic=fixed_monotonic(), new_run_id=lambda: "run-types",
    )
    assert (record.execution_status, record.failure_class) == ("failed", "load_rejected")
    assert record.failure_details == {
        "code": "INVALID_RUN_REQUEST",
        "detail": {"field_types": {"scenario_version": "int", "evidence_variant": "object"}},
    }
    assert (record.scenario_id, record.scenario_version, record.evidence_variant) == (
        "fire-smoke-room-01", "<int>", "<object>"
    )
    assert sink.submissions == []
    json.dumps(record.to_dict())


async def _failing(kind: str) -> ScenarioRunRecord:
    class Raising(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> SubmissionResult:
            raise RuntimeError("down")

    class Malformed(ReferenceIngestionSink):
        async def submit(self, submission: EvidenceSubmission) -> Any:
            return None

    async def failing_sleep(_: float) -> None:
        raise RuntimeError("timer")

    stopped = ReplayControl()
    stopped.request_stop()
    request = RunRequest("fire-smoke-room-01", "r1", "clean")
    paced = ReplayConfig(ORIGIN, 1.0)
    cases: dict[str, Any] = {
        "unknown-condition": (RunRequest("fire-smoke-room-01", "r1", "irrelevant"), UNPACED, {}),
        "wrong-request-type": (RunRequest("fire-smoke-room-01", "r1", object()), UNPACED, {}),
        "naive-origin": (request, ReplayConfig(datetime(2026, 1, 1), 1.0), {}),
        "origin-not-datetime": (request, ReplayConfig(None, 1.0), {}),
        "huge-speed": (request, ReplayConfig(ORIGIN, 10**5000), {}),
        "sink-raises": (request, UNPACED, {"sink": Raising()}),
        "malformed-result": (request, UNPACED, {"sink": Malformed()}),
        "pacing-fails": (request, paced, {"sleep": failing_sleep}),
        "stopped": (request, paced, {"control": stopped}),
    }
    run_request, config, extra = cases[kind]
    return await run_scenario(
        REPO_SCENARIOS, run_request, extra.pop("sink", ReferenceIngestionSink()), config,
        **{"sleep": no_sleep, **extra},
    )


@pytest.mark.parametrize("kind", [
    "unknown-condition", "wrong-request-type", "naive-origin", "origin-not-datetime",
    "huge-speed", "sink-raises", "malformed-result", "pacing-fails", "stopped",
])
async def test_every_failed_or_cancelled_record_exports_as_json(kind: str) -> None:
    record = await _failing(kind)
    assert record.execution_status in {"failed", "cancelled"}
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
        assert from_seeds.execution_status == "completed"


async def test_batch_runs_do_not_read_the_catalog_again(tmp_path: Path) -> None:
    root = tmp_path / "scenarios"
    shutil.copytree(REPO_SCENARIOS, root)
    seeds = load_seed_catalog(root)
    shutil.rmtree(root)  # a run that re-read or re-validated the files would fail
    record, _ = await run("fire-smoke-room-01", "conflicting", catalog=seeds)
    assert record.execution_status == "completed"
    assert record.source_path == "fire/fire-smoke-room-01/r1.json"


@pytest.mark.parametrize(("make", "type_name"), [
    pytest.param(lambda: str(REPO_SCENARIOS), "str", id="root-as-string"),
    pytest.param(lambda: ("fire/fire-smoke-room-01/r1.json",), "tuple", id="tuple-of-paths"),
    # Seeds that did pass validation still cannot stand in for the snapshot.
    pytest.param(lambda: load_seed_catalog(REPO_SCENARIOS).seeds, "tuple",
                 id="tuple-of-validated-seeds"),
    pytest.param(lambda: list(load_seed_catalog(REPO_SCENARIOS)), "list", id="list-of-seeds"),
])
async def test_wrong_catalog_type_is_a_recorded_rejection(
    make: Callable[[], Any], type_name: str
) -> None:
    record, sink = await run("fire-smoke-room-01", "clean", catalog=make())
    assert (record.execution_status, record.failure_class) == ("failed", "load_rejected")
    assert record.failure_details == {
        "code": "INVALID_CATALOG_SOURCE", "detail": {"type": type_name}
    }
    assert sink.submissions == []
    json.dumps(record.to_dict())


async def test_catalog_root_is_loaded_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reading and validating every file used to block every other run on the loop.
    threads: list[bool] = []
    original = runner.load_scenario_run

    def recording(*args: Any) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return original(*args)

    monkeypatch.setattr(runner, "load_scenario_run", recording)
    record, _ = await run("equipment-ahu-fan-fault-01", "missing")
    assert record.execution_status == "completed"
    assert threads == [False]


async def test_run_is_selected_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    # Generating the instance from a shared snapshot is blocking work too.
    threads: list[bool] = []
    original = runner.select_scenario_run

    def recording(*args: Any) -> Any:
        threads.append(threading.current_thread() is threading.main_thread())
        return original(*args)

    monkeypatch.setattr(runner, "select_scenario_run", recording)
    catalog = load_seed_catalog(REPO_SCENARIOS)
    record, _ = await run("fire-smoke-room-01", "delayed", catalog=catalog)
    assert record.execution_status == "completed"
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


def start_run(sink: ReferenceIngestionSink, **kwargs: Any) -> "asyncio.Future[ScenarioRunRecord]":
    return asyncio.ensure_future(run_scenario(
        load_seed_catalog(REPO_SCENARIOS), RunRequest("fire-smoke-room-01", "r1", "clean"),
        sink, kwargs.pop("config", UNPACED), **kwargs,
    ))


async def test_cancel_before_preparation_starts_prepares_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = GatedSelection()
    monkeypatch.setattr(runner, "select_scenario_run", gate)
    sink = ReferenceIngestionSink()
    task = start_run(sink)
    task.cancel()  # before the task's first step
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (gate.calls, sink.submissions) == (0, [])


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
    sink = ReferenceIngestionSink()
    stepped: list[str] = []
    task = start_run(sink, new_run_id=lambda: stepped.append("run-q") or "run-q")
    await asyncio.sleep(0)  # the run's first step queues its preparation
    assert stepped == ["run-q"] and not gate.started.is_set()  # queued, not running
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    busy.set()
    await occupied
    executor.shutdown(wait=True)  # runs every job still queued
    assert (gate.calls, sink.submissions) == (0, [])


async def test_cancel_during_preparation_lets_the_worker_finish_and_delivers_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A worker thread cannot be interrupted: cancelling the run stops waiting for it,
    # and the worker completes on its own with its result discarded (§11).
    gate = GatedSelection()
    monkeypatch.setattr(runner, "select_scenario_run", gate)
    sink = ReferenceIngestionSink()
    task = start_run(sink)
    assert await asyncio.to_thread(gate.started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.release.set()
    assert await asyncio.to_thread(gate.finished.wait, 5)
    await asyncio.sleep(0)
    assert sink.submissions == []


async def test_cancel_after_preparation_before_the_first_event_delivers_nothing() -> None:
    waiting = asyncio.Event()

    async def blocking_sleep(_: float) -> None:
        waiting.set()
        await asyncio.Event().wait()  # until cancelled

    sink = ReferenceIngestionSink()
    # The first event is at 2 000 ms, so a paced run waits before delivering it.
    task = start_run(sink, config=ReplayConfig(ORIGIN, 1.0), sleep=blocking_sleep)
    await asyncio.wait_for(waiting.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sink.submissions == []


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
    sink = ReferenceIngestionSink()
    with pytest.raises(error):
        await run_scenario(
            load_seed_catalog(REPO_SCENARIOS), RunRequest("fire-smoke-room-01", "r1", "clean"),
            sink, UNPACED, sleep=no_sleep, new_run_id=lambda: value,
        )
    assert (prepared, sink.submissions) == ([], [])


@pytest.mark.parametrize("run_id", ["run-0001", "a" * 128, "batch:7.run_2"])
async def test_stable_run_ids_are_accepted(run_id: str) -> None:
    record, sink = await run("fire-smoke-room-01", "missing", run_id=run_id)
    assert record.run_id == run_id and {s.run_id for s in sink.submissions} == {run_id}


async def test_default_run_ids_are_stable_ids() -> None:
    record = await run_scenario(
        REPO_SCENARIOS, RunRequest("fire-smoke-room-01", "r1", "clean"),
        ReferenceIngestionSink(), UNPACED, sleep=no_sleep,
    )
    assert len(record.run_id) == 36 and record.execution_status == "completed"
