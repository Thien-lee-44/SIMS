"""Run the report comparison with one shared model and timed point access."""

from __future__ import annotations

import json
import signal
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path
from time import perf_counter, process_time
from types import FrameType
from typing import TextIO, cast

import numpy as np
from numpy.typing import NDArray

from incident_platform.buildings.analysis.measurement_search import (
    PossibleRun,
    ReadingChoice,
    SearchSettings,
)

from .calibration import CalibrationRow, SourceCheck
from .files import Record, file_hash, read_object, read_records, utc_now, write_json
from .search_model import SharedErrorSearch
from .settings import (
    BUDGETS,
    DEFAULT_DEADLINE_SECONDS,
    DEFAULT_READ_COST,
    DEFAULT_REJECT_COST,
    DEFAULT_ROOM_WATCH_THRESHOLD,
    DEFAULT_SOURCE_CUTOFF,
    DEFAULT_WAIT_COST_PER_SECOND,
    DEPTH_HORIZONS,
    DEPTH_POLICIES,
    POLICIES,
    SENSITIVITY_SOURCE_CUTOFF,
    WORLDS,
    NoiseModel,
    Policy,
)
from .shared_bayes import SharedBayesKernel

POLICY_CPU_LIMIT_SECONDS = 10.0
OBSERVATION_SECONDS = (-300, 0, 300, 600)
ROOM_INTERVAL_SECONDS = 60
ROOM_MODEL_STEP_SECONDS = 300
GROUP_COUNT = 9
EPISODES_PER_GROUP = 24
NORMAL_CALIBRATION_COUNT = 160
SIGNATURE_COUNT = 450
NORMAL_SOURCE = "normal"
HOLDOUT_LAYOUT = "simulated_holdout"
QUERY_START_SECOND = 2700
type BeliefEvents = list[tuple[int, NDArray[np.float64]]]


@dataclass(frozen=True)
class GroupInput:
    data: Path
    output: Path
    group: str
    policies: tuple[str, ...] = POLICIES
    rotate_policy_order: bool = False


@dataclass(frozen=True)
class ObservationCase:
    case_id: str
    world: str
    values: tuple[float | None, ...]
    history: tuple[float, ...]


@dataclass
class PolicyProgress:
    events: BeliefEvents = field(default_factory=list)
    initial_cpu_ms: float = 0.0
    point_reads: int = 0
    missing_reads: int = 0
    second: int = 0
    reading_order: list[str] = field(default_factory=list)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"Give {name} a finite numeric value.")
    return float(value)


def _numbers(value: object, count: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f"Give {name} exactly one value per feature.")
    return tuple(_number(item, name) for item in value)


def _names(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"Give {name} a list of nonempty names.")
    if len(value) != len(set(value)):
        raise ValueError(f"Repeated names are not allowed in {name}.")
    return tuple(value)


def _check_training(data: Record) -> None:
    for name in ("group", "design", "handler"):
        if not isinstance(data.get(name), str) or not data[name]:
            raise ValueError("Training needs nonempty group, building and air-unit names.")
    points = _names(data.get("point_names"), "point_names")
    rooms = set(_names(data.get("room_names"), "room_names"))
    served = set(_names(data.get("served_rooms"), "served_rooms"))
    if not served or not served <= rooms:
        raise ValueError("The air unit must serve known rooms in its building.")
    choices = data.get("choices")
    count = len(points) * len(OBSERVATION_SECONDS)
    if not points or not rooms or not isinstance(choices, list) or len(choices) != count:
        raise ValueError("The training group needs every point at all four observation times.")
    expected_keys = [(second, point) for second in OBSERVATION_SECONDS for point in points]
    actual_keys = []
    choice_names = []
    for choice in choices:
        if not isinstance(choice, dict) or type(choice.get("second")) is not int:
            raise ValueError("Each reading choice needs a whole observation second.")
        choice_name = choice.get("name")
        selected_points = _names(choice.get("points"), "choice points")
        cuts = _numbers(choice.get("cuts"), 2, "choice cuts")
        if (
            not isinstance(choice_name, str)
            or not choice_name
            or len(selected_points) != 1
            or cuts[0] >= cuts[1]
        ):
            raise ValueError("Each named choice must read one physical point with increasing cuts.")
        choice_names.append(choice_name)
        actual_keys.append((choice["second"], selected_points[0]))
    if len(set(choice_names)) != count or actual_keys != expected_keys:
        raise ValueError("The point/time choice list has duplicates, gaps or a changed order.")
    candidate = data.get("candidate_mask")
    if (
        not isinstance(candidate, list)
        or len(candidate) != count
        or any(type(v) is not bool for v in candidate)
    ):
        raise ValueError("Give every feature an explicit candidate flag.")
    automatic = [i for i, (second, _) in enumerate(expected_keys) if second < 0]
    if any(candidate[i] for i in automatic) or not any(candidate):
        raise ValueError("Past automatic readings cannot spend the query budget.")
    if data.get("automatic_indexes") != automatic or data.get("candidate_indexes") != [
        i for i, flag in enumerate(candidate) if flag
    ]:
        raise ValueError("The declared automatic and candidate lists do not match the choices.")
    if any(
        scale <= 0 for scale in _numbers(data.get("feature_noise_scales"), count, "noise scales")
    ):
        raise ValueError("Every feature needs a positive noise scale.")
    signatures = data.get("signature_rows")
    if not isinstance(signatures, list) or len(signatures) != SIGNATURE_COUNT:
        raise ValueError("The group needs all declared training signatures.")
    for row in signatures:
        if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row["source"]:
            raise ValueError("Each training signature needs its source class.")
        _numbers(row.get("readings"), count, "signature readings")
        by_step = row.get("rooms_by_step")
        if not isinstance(by_step, list) or len(by_step) != len(OBSERVATION_SECONDS) - 1:
            raise ValueError("Each signature needs room sets at the three decision times.")
        for step in by_step:
            if not set(_names(step, "signature room set")) <= rooms:
                raise ValueError("A signature names a room outside its building.")
    normal = data.get("normal_calibration_rows")
    expected_rho = {str(rho) for rho, _ in WORLDS.values()}
    if not isinstance(normal, dict) or set(normal) != expected_rho:
        raise ValueError("Normal calibration must include both declared correlation levels.")
    for rows in normal.values():
        if not isinstance(rows, list) or len(rows) != NORMAL_CALIBRATION_COUNT:
            raise ValueError("Each correlation level needs all normal calibration rows.")
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("Each normal calibration row must be an object.")
            _numbers(row.get("readings"), count, "normal readings")
            _numbers(row.get("history"), count, "normal history")


def _check_truth(row: Record, data: Record, group: str) -> None:
    if (
        row.get("group") != group
        or row.get("design") != data["design"]
        or row.get("handler") != data["handler"]
    ):
        raise ValueError(
            "Scoring answers must use the same group, building and air unit as training."
        )
    if type(row.get("is_fault")) is not bool or row.get("excluded") is not False:
        raise ValueError(
            "Every planned episode must have a fault flag and remain in the scored group."
        )
    source = row.get("source")
    if not isinstance(source, str) or source not in {
        item["source"] for item in data["signature_rows"]
    }:
        raise ValueError("The scoring source is not one of the group's supported classes.")
    if row["is_fault"] != (source != NORMAL_SOURCE):
        raise ValueError("The fault flag and source class disagree.")
    for name in (
        "sensor_bias_unobservable_in_query_window",
        "sensor_bias_unobservable_in_passive_and_query_window",
    ):
        if type(row.get(name)) is not bool:
            raise ValueError("Scoring requires explicit sensor observability flags.")
    if "fault_applied_to_query_start_sample" not in row or "normal_regime" not in row:
        raise ValueError("Scoring needs explicit initial-fault and normal-regime fields.")
    flag = row["fault_applied_to_query_start_sample"]
    if flag is not None and type(flag) is not bool:
        raise ValueError("The initial fault flag must be a Boolean or explicit null.")
    query_start = _number(row.get("common_query_start_seconds"), "query start")
    if query_start != QUERY_START_SECOND:
        raise ValueError("The common query start must match the study.")
    if row["is_fault"]:
        if _number(row.get("onset_seconds"), "fault onset") >= _number(
            row.get("end_seconds"), "fault end"
        ):
            raise ValueError("The fault must end after it starts.")
    elif row.get("onset_seconds") is not None or row.get("end_seconds") is not None:
        raise ValueError("Normal episodes do not have a fault onset or end.")
    if not isinstance(row.get("parameters"), dict):
        raise TypeError("Scoring needs the physical case parameters.")
    _number(row["parameters"].get("strength"), "injected strength")
    intervals = row.get("impact_60s")
    expected_starts = list(range(0, DEFAULT_DEADLINE_SECONDS, ROOM_INTERVAL_SECONDS))
    if not isinstance(intervals, list) or len(intervals) != len(expected_starts):
        raise ValueError("Room scoring needs the complete minute-by-minute answer sequence.")
    rooms = set(data["room_names"])
    for interval, expected_start in zip(intervals, expected_starts, strict=True):
        if (
            not isinstance(interval, dict)
            or type(interval.get("start_offset_seconds")) is not int
            or interval["start_offset_seconds"] != expected_start
            or type(interval.get("duration_seconds")) is not int
            or interval["duration_seconds"] != ROOM_INTERVAL_SECONDS
        ):
            raise ValueError(
                "Room answer intervals must cover the full deadline once in time order."
            )
        if not set(_names(interval.get("rooms"), "affected rooms")) <= rooms:
            raise ValueError("An affected room is outside the building.")


def _load_group(args: GroupInput) -> tuple[Record, list[ObservationCase], dict[str, Record]]:
    if not args.group or any(not (letter.isalnum() or letter in "_-") for letter in args.group):
        raise ValueError("Use a group name, not a file path.")
    groups = [
        {path.stem for path in (args.data / part).glob("*.json")}
        for part in ("training", "cases", "truth")
    ]
    if (
        len(groups[0]) != GROUP_COUNT
        or any(group != groups[0] for group in groups)
        or args.group not in groups[0]
    ):
        raise ValueError("The study needs matching input files for all nine groups.")
    data = read_object(args.data / "training" / f"{args.group}.json")
    if data.get("group") != args.group:
        raise ValueError("The training group does not match its file name.")
    _check_training(data)
    raw_truth = read_records(args.data / "truth" / f"{args.group}.json")
    truths: dict[str, Record] = {}
    for row in raw_truth:
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in truths:
            raise ValueError("Each independent episode needs a unique nonempty case ID.")
        _check_truth(row, data, args.group)
        truths[case_id] = row
    if len(truths) != EPISODES_PER_GROUP:
        raise ValueError("Each group must contain exactly twenty-four independent episodes.")
    cases: list[ObservationCase] = []
    seen: set[tuple[str, str]] = set()
    count = len(data["choices"])
    for row in read_records(args.data / "cases" / f"{args.group}.json"):
        case_id, world = row.get("case_id"), row.get("world")
        if (
            not isinstance(case_id, str)
            or case_id not in truths
            or not isinstance(world, str)
            or world not in WORLDS
            or row.get("group") != args.group
        ):
            raise ValueError("Each observation must match its episode, world and group.")
        if (case_id, world) in seen:
            raise ValueError("An episode can occur only once within each observation world.")
        seen.add((case_id, world))
        values = row.get("values")
        if not isinstance(values, list) or len(values) != count:
            raise ValueError("Give each observation one value or explicit null per feature.")
        readings = tuple(
            None if value is None else _number(value, "observation") for value in values
        )
        history = _numbers(row.get("history"), count, "observation history")
        cases.append(ObservationCase(case_id, world, readings, history))
    if seen != {(case_id, str(world)) for case_id in truths for world in WORLDS}:
        raise ValueError("Every episode must appear in all four observation worlds.")
    return data, cases, truths


def corrected(values: Sequence[float | None], history: Sequence[float]) -> list[float | None]:
    if len(values) != len(history):
        raise ValueError("A historical residual is required for every feature.")
    return [None if v is None else float(v - h) for v, h in zip(values, history, strict=True)]


def make_kernel(
    data: Record, rho: float, missing: float, budget: int = 8
) -> tuple[SharedBayesKernel, Record]:
    _check_training(data)
    if budget not in BUDGETS or (rho, missing) not in WORLDS.values():
        raise ValueError("Use a declared observation world and reading budget.")
    costs = (DEFAULT_REJECT_COST, DEFAULT_READ_COST, DEFAULT_WAIT_COST_PER_SECOND)
    if any(not isfinite(cost) or cost <= 0 for cost in costs):
        raise ValueError(
            "Every shared decision, reading and waiting cost must be finite and positive."
        )
    choices = tuple(
        ReadingChoice(c["name"], int(c["second"]), tuple(c["points"]), tuple(c["cuts"]))
        for c in data["choices"]
    )
    signatures = data["signature_rows"]
    # Training validation above guarantees complete finite calibration readings.
    normal: list[CalibrationRow] = [
        {"readings": cast(list[float], corrected(r["readings"], r["history"]))}
        for r in data["normal_calibration_rows"][str(rho)]
    ]
    paths = tuple(
        PossibleRun(
            r["source"], tuple(r["readings"]), tuple(frozenset(s) for s in r["rooms_by_step"])
        )
        for r in signatures
    )
    scales = np.asarray(data["feature_noise_scales"], dtype=float)
    t0, c0 = perf_counter(), process_time()
    check = SourceCheck(signatures, normal, scales)
    settings = SearchSettings(
        budget,
        DEFAULT_DEADLINE_SECONDS,
        DEFAULT_REJECT_COST,
        DEFAULT_READ_COST,
        DEFAULT_WAIT_COST_PER_SECOND,
        missing,
    )
    original = SharedErrorSearch(choices, paths, check, settings, normal)
    shared = SharedBayesKernel(
        original, source_names=check.sources, candidate_mask=data["candidate_mask"]
    )
    metadata = shared.metadata()
    metadata.update(
        rho=rho,
        missing_parameter=missing,
        preparation_cpu_ms=(process_time() - c0) * 1000,
        preparation_wall_ms=(perf_counter() - t0) * 1000,
        history_correction="subtract the same healthy-history residual once",
        noise_fit="160 normal-only draws at the declared rho on this known DT",
        noise_covariance=check.noise[NoiseModel.SHARED].tolist(),
    )
    return shared, metadata


def run_policy(
    shared: SharedBayesKernel,
    case: ObservationCase,
    budget: int,
    policy: str,
    log: TextIO,
    progress: PolicyProgress | None = None,
) -> tuple[Record, BeliefEvents]:
    # Truth, mechanism, severity and future controls are not function arguments.
    if budget not in BUDGETS or policy not in (*POLICIES, *DEPTH_POLICIES):
        raise ValueError("Use one of the declared budgets and methods.")
    if len(case.values) != len(shared.choices) or len(case.history) != len(shared.choices):
        raise ValueError("The observation has a different feature count from the fitted model.")
    t0, c0 = perf_counter(), process_time()

    def received_value(index: int, now: int) -> float | None:
        if shared.choices[index].second > now:
            raise ValueError("A future sample was requested before availability.")
        value = case.values[index]
        return None if value is None else float(value - case.history[index])

    weights = shared.initial_log_weights()
    for index, choice in enumerate(shared.choices):
        if choice.second < 0:
            if choice.second != OBSERVATION_SECONDS[0]:
                raise ValueError("Only the declared past samples may seed the initial belief.")
            weights = shared.observe(weights, index, received_value(index, -300))
    initial_cpu_ms = (process_time() - c0) * 1000
    initial_wall_ms = (perf_counter() - t0) * 1000
    start_belief = weights.copy()
    events = [(0, start_belief)]
    if progress is not None:
        progress.events = events
        progress.initial_cpu_ms = initial_cpu_ms
    log.write(
        json.dumps(
            {
                "event": "initial_automatic_evidence",
                "episode_id": case.case_id,
                "world": case.world,
                "budget": budget,
                "policy": policy,
                "source_available_seconds": -300,
                "decision_start_seconds": 0,
                "automatic_point_count": sum(c.second < 0 for c in shared.choices),
                "source_posterior": shared.source_posterior(weights),
            }
        )
        + "\n"
    )
    used: frozenset[tuple[int, str]] = frozenset()
    remaining = budget
    second = 0
    selected: list[int] = []
    decision_count = 0
    common_cpu = ranking_cpu = common_wall = ranking_wall = 0.0
    likelihood_cpu = likelihood_wall = 0.0
    missing_reads = 0
    while remaining:
        allowed = shared.allowed(used, second, remaining)
        plan = shared.plan(weights, allowed, second, remaining, policy)
        decision_count += 1
        common_cpu += plan.common_cpu_seconds
        ranking_cpu += plan.ranking_cpu_seconds
        common_wall += plan.common_wall_seconds
        ranking_wall += plan.ranking_wall_seconds
        log.write(
            json.dumps(
                {
                    "event": "select_or_stop",
                    "episode_id": case.case_id,
                    "world": case.world,
                    "budget": budget,
                    "policy": policy,
                    "decision_offset_seconds": second,
                    "remaining": remaining,
                    "selected_index": plan.selected_index,
                    "recommended_index": plan.recommended_index,
                    "stop_risk": plan.stop_risk,
                    "continuation_risk": plan.continuation_risk,
                    "continuation_values": plan.continuation_values,
                    "ranking_horizon_steps": DEPTH_HORIZONS.get(
                        policy, (2 if policy == Policy.APPLEWORM else 1, 2)
                    )[0],
                    "stop_horizon_steps": DEPTH_HORIZONS.get(policy, (2, 2))[1],
                    "ranking": plan.ranking,
                    "reason": plan.reason,
                },
                allow_nan=False,
            )
            + "\n"
        )
        if plan.selected_index is None:
            break
        index = plan.selected_index
        if not 0 <= index < len(shared.choices):
            raise ValueError("The selected reading is outside the candidate list.")
        choice = shared.choices[index]
        if not allowed[index] or not shared.candidate_mask[index]:
            raise ValueError("The selected reading is not eligible at this decision.")
        if not second <= choice.second <= DEFAULT_DEADLINE_SECONDS:
            raise ValueError("The selected reading falls outside the remaining time window.")
        if (
            not used.isdisjoint(shared.keys[index])
            or not 0 < int(shared.counts[index]) <= remaining
        ):
            raise ValueError(
                "A reading cannot repeat a sample or exceed the remaining point budget."
            )
        requested_at = second
        second = int(choice.second)
        # This is the only point where the chosen future value is exposed.
        value = received_value(index, second)
        c1, t1 = process_time(), perf_counter()
        weights = shared.observe(weights, index, value)
        likelihood_cpu += process_time() - c1
        likelihood_wall += perf_counter() - t1
        selected.append(index)
        used |= shared.keys[index]
        remaining -= int(shared.counts[index])
        missing_reads += int(value is None)
        events.append((second, weights.copy()))
        if progress is not None:
            progress.point_reads = budget - remaining
            progress.missing_reads = missing_reads
            progress.second = second
            progress.reading_order = [shared.choices[i].name for i in selected]
        log.write(
            json.dumps(
                {
                    "event": "measurement_return",
                    "episode_id": case.case_id,
                    "world": case.world,
                    "budget": budget,
                    "policy": policy,
                    "requested_at_seconds": requested_at,
                    "available_at_seconds": second,
                    "received_at_seconds": second,
                    "choice": choice.name,
                    "index": index,
                    "value": value,
                    "missing": value is None,
                    "budget_remaining": remaining,
                    "source_posterior": shared.source_posterior(weights),
                },
                allow_nan=False,
            )
            + "\n"
        )
    c1, t1 = process_time(), perf_counter()
    decision = shared.source_decision(weights, DEFAULT_SOURCE_CUTOFF)
    sensitivity = shared.source_decision(weights, SENSITIVITY_SOURCE_CUTOFF)
    likelihood_cpu += process_time() - c1
    likelihood_wall += perf_counter() - t1
    log.write(
        json.dumps(
            {
                "event": "source_decision",
                "episode_id": case.case_id,
                "world": case.world,
                "budget": budget,
                "policy": policy,
                "offset_seconds": second,
                "decision": decision,
                "decision_090": sensitivity,
            },
            allow_nan=False,
        )
        + "\n"
    )
    return {
        "chosen_source": decision["chosen_source"],
        "top_source": decision["top_source"],
        "confidence": decision["source_share"],
        "posterior": decision["posterior"],
        "chosen_source_090": sensitivity["chosen_source"],
        "stop_seconds": second,
        "commit_seconds": second if decision["chosen_source"] is not None else None,
        "point_reads": budget - remaining,
        "missing_reads": missing_reads,
        "reading_order": [shared.choices[i].name for i in selected],
        "initial_cpu_ms": initial_cpu_ms,
        "initial_wall_ms": initial_wall_ms,
        "common_cpu_ms": common_cpu * 1000,
        "ranking_cpu_ms": ranking_cpu * 1000,
        "decision_cpu_ms": (common_cpu + ranking_cpu) * 1000,
        "decision_wall_ms": (common_wall + ranking_wall) * 1000,
        "likelihood_cpu_ms": likelihood_cpu * 1000,
        "likelihood_wall_ms": likelihood_wall * 1000,
        "decision_count": decision_count,
        "timed_out": False,
    }, events


class PlannerTimeout(Exception):
    pass


def timed_policy(
    shared: SharedBayesKernel, case: ObservationCase, budget: int, policy: str, log: TextIO
) -> tuple[Record, BeliefEvents]:
    """Keep a time limit failure as an undecided case."""
    progress = PolicyProgress()

    def expired(signum: int, frame: FrameType | None) -> None:
        raise PlannerTimeout("10 process-CPU-second policy cap reached")

    old = signal.signal(signal.SIGPROF, expired)
    t0, c0 = perf_counter(), process_time()
    signal.setitimer(signal.ITIMER_PROF, POLICY_CPU_LIMIT_SECONDS)
    try:
        return run_policy(shared, case, budget, policy, log, progress)
    except PlannerTimeout as error:
        elapsed_cpu = (process_time() - c0) * 1000
        elapsed_wall = (perf_counter() - t0) * 1000
        events = progress.events or [(0, shared.initial_log_weights())]
        initial = progress.initial_cpu_ms
        log.write(
            json.dumps(
                {
                    "event": "cpu_timeout",
                    "episode_id": case.case_id,
                    "world": case.world,
                    "budget": budget,
                    "policy": policy,
                    "cpu_ms": elapsed_cpu,
                    "wall_ms": elapsed_wall,
                    "included_in_case_count": True,
                    "message": str(error),
                }
            )
            + "\n"
        )
        return {
            "chosen_source": None,
            "top_source": None,
            "confidence": None,
            "posterior": {},
            "chosen_source_090": None,
            "stop_seconds": progress.second,
            "commit_seconds": None,
            "point_reads": progress.point_reads,
            "missing_reads": progress.missing_reads,
            "reading_order": progress.reading_order,
            "initial_cpu_ms": initial,
            "initial_wall_ms": 0,
            "common_cpu_ms": max(0, elapsed_cpu - initial),
            "ranking_cpu_ms": 0,
            "decision_cpu_ms": max(0, elapsed_cpu - initial),
            "decision_wall_ms": elapsed_wall,
            "likelihood_cpu_ms": 0,
            "likelihood_wall_ms": 0,
            "decision_count": 0,
            "timed_out": True,
            "timing_scope": "censored total CPU; component allocation unavailable",
        }, events
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, old)


def score_rooms(
    shared: SharedBayesKernel, events: BeliefEvents, truth: Record, log: TextIO, identity: Record
) -> Record:
    missed = extra = 0.0
    tracking_cpu = tracking_wall = 0.0
    if (
        not events
        or events[0][0] != 0
        or any(later[0] < earlier[0] for earlier, later in pairwise(events))
    ):
        raise ValueError(
            "Room scoring needs beliefs in time order, starting at the common query time."
        )
    if len(truth["impact_60s"]) != DEFAULT_DEADLINE_SECONDS // ROOM_INTERVAL_SECONDS:
        raise ValueError("The room metric needs ten one-minute truth intervals.")
    for interval_index, interval in enumerate(truth["impact_60s"]):
        start = interval["start_offset_seconds"]
        duration = interval["duration_seconds"]
        if start != interval_index * ROOM_INTERVAL_SECONDS or duration != ROOM_INTERVAL_SECONDS:
            raise ValueError("Room intervals must stay within the declared decision deadline.")
        # Last received observation at or before this interval's start.
        belief = next(w for t, w in reversed(events) if t <= start)
        model_step = min(int(start // ROOM_MODEL_STEP_SECONDS), shared.room_steps - 1)
        c0, t0 = process_time(), perf_counter()
        watched = shared.watch_rooms(belief, model_step, DEFAULT_ROOM_WATCH_THRESHOLD)
        probabilities = shared.room_probabilities(belief, model_step)
        tracking_cpu += process_time() - c0
        tracking_wall += perf_counter() - t0
        actual = set(interval["rooms"])
        miss = len(actual - watched) * duration / 60
        unnecessary = len(watched - actual) * duration / 60
        missed += miss
        extra += unnecessary
        log.write(
            json.dumps(
                dict(
                    event="room_watch",
                    **identity,
                    interval_start_seconds=start,
                    interval_end_seconds=start + duration,
                    posterior_uses_observations_through=max(t for t, _ in events if t <= start),
                    model_step=model_step,
                    watch_rooms=sorted(watched),
                    room_posterior=probabilities,
                    truth_rooms=sorted(actual),
                    missed_room_minutes=miss,
                    extra_room_minutes=unnecessary,
                ),
                allow_nan=False,
            )
            + "\n"
        )
    return {
        "missed_room_minutes": missed,
        "extra_room_minutes": extra,
        "tracking_cpu_ms": tracking_cpu * 1000,
        "tracking_wall_ms": tracking_wall * 1000,
    }


def score(args: GroupInput) -> None:
    if args.policies not in (POLICIES, DEPTH_POLICIES):
        raise ValueError("Use the complete report or depth comparison method list.")
    data, cases, truths = _load_group(args)
    training_path = args.data / "training" / f"{args.group}.json"
    output = Path(args.output)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "rows").mkdir(exist_ok=True)
    (output / "attempts").mkdir(exist_ok=True)
    rows: list[Record] = []
    metadata: list[Record] = []
    for part in ("logs", "attempts", "rows", "model_metadata"):
        suffix = "jsonl" if part in ("logs", "attempts") else "json"
        if (output / part / f"{args.group}.{suffix}").exists():
            raise FileExistsError("This group already has saved output. Use a new run folder.")
    with (
        (output / "logs" / f"{args.group}.jsonl").open("x", encoding="utf-8") as log,
        (output / "attempts" / f"{args.group}.jsonl").open("x", encoding="utf-8") as attempts,
    ):
        for world, (rho, missing) in WORLDS.items():
            shared, meta = make_kernel(data, rho, missing)
            if args.policies == DEPTH_POLICIES:
                meta.update(
                    research_selector="Expected source-decision loss plus read and wait costs at each method's recorded planning depth.",
                    common_stopping="Continue when the selected action's value at its stopping depth is below the current stop risk; costs and final source cutoff stay the same.",
                    planning_horizons={name: list(steps) for name, steps in DEPTH_HORIZONS.items()},
                    method_order="Rotate the method order with each episode; rebuild belief for every method.",
                )
            metadata.append(
                dict(
                    world=world, group=args.group, training_sha256=file_hash(training_path), **meta
                )
            )
            group_cases = [case for case in cases if case.world == world]
            if len(group_cases) != EPISODES_PER_GROUP:
                raise ValueError("Each observation world must contain the complete episode group.")
            for budget in BUDGETS:
                for case_index, case in enumerate(group_cases):
                    shift = case_index % len(args.policies) if args.rotate_policy_order else 0
                    policies = args.policies[shift:] + args.policies[:shift]
                    for policy in policies:
                        row, events = timed_policy(shared, case, budget, policy, log)
                        truth = truths[case.case_id]
                        identity = {
                            "episode_id": case.case_id,
                            "world": world,
                            "budget": budget,
                            "policy": policy,
                        }
                        room_scores = score_rooms(shared, events, truth, log, identity)
                        expected = truth["source"]
                        chosen = row["chosen_source"]
                        chosen90 = row["chosen_source_090"]
                        fault = truth["is_fault"]
                        active_at_decision = bool(
                            fault
                            and truth["onset_seconds"]
                            <= truth["common_query_start_seconds"] + row["stop_seconds"]
                            < truth["end_seconds"]
                        )
                        record = dict(
                            **identity,
                            layout=truth["design"],
                            layout_split="structural_holdout"
                            if truth["design"] == HOLDOUT_LAYOUT
                            else "reference",
                            handler=truth["handler"],
                            mechanism=truth["mechanism"],
                            expected_source=expected,
                            is_fault=fault,
                            normal_variant=truth.get("normal_regime"),
                            correct=chosen == expected,
                            wrong=chosen is not None and chosen != expected,
                            undecided=chosen is None,
                            false_normal=bool(fault and chosen == NORMAL_SOURCE),
                            normal_false_commit=bool(
                                not fault and chosen not in (None, NORMAL_SOURCE)
                            ),
                            false_normal_active_fault=bool(
                                fault and chosen == NORMAL_SOURCE and active_at_decision
                            ),
                            fault_active_at_decision=active_at_decision,
                            fault_applied_to_initial_query_sample=truth[
                                "fault_applied_to_query_start_sample"
                            ],
                            sensor_bias_unobservable_in_query_window=truth[
                                "sensor_bias_unobservable_in_query_window"
                            ],
                            sensor_bias_unobservable_in_passive_and_query_window=truth[
                                "sensor_bias_unobservable_in_passive_and_query_window"
                            ],
                            injected_strength=truth["parameters"]["strength"],
                            correct_090=chosen90 == expected,
                            wrong_090=chosen90 is not None and chosen90 != expected,
                            undecided_090=chosen90 is None,
                            **row,
                            **room_scores,
                        )
                        if policy in DEPTH_HORIZONS:
                            ranking_steps, stop_steps = DEPTH_HORIZONS[policy]
                            record.update(
                                ranking_horizon_steps=ranking_steps,
                                stop_horizon_steps=stop_steps,
                            )
                        attempts.write(json.dumps(record, allow_nan=False) + "\n")
                        attempts.flush()
                        rows.append(record)
                print(
                    json.dumps(
                        {
                            "event": "scored_setting",
                            "group": args.group,
                            "world": world,
                            "budget": budget,
                            "rows": len(rows),
                            "at": utc_now(),
                        }
                    ),
                    flush=True,
                )
    if len(rows) != EPISODES_PER_GROUP * len(WORLDS) * len(BUDGETS) * len(args.policies):
        raise ValueError("The output is incomplete for the declared methods and budgets.")
    write_json(output / "rows" / f"{args.group}.json", rows)
    write_json(output / "model_metadata" / f"{args.group}.json", metadata)


def automatic(args: GroupInput) -> None:
    """Read every point only when its sample time arrives, with no extra read cost."""
    data, cases, truth = _load_group(args)
    rows: list[Record] = []
    for world, (rho, missing) in WORLDS.items():
        shared, _ = make_kernel(data, rho, missing)
        for case in [case for case in cases if case.world == world]:
            weights = shared.initial_log_weights()
            events: list[Record] = []
            first_commit: Record | None = None
            for second in OBSERVATION_SECONDS:
                for i, choice in enumerate(shared.choices):
                    if choice.second == second:
                        value = case.values[i]
                        received = None if value is None else float(value - case.history[i])
                        weights = shared.observe(weights, i, received)
                if second < 0:
                    continue
                decision = shared.source_decision(weights, DEFAULT_SOURCE_CUTOFF)
                events.append(dict(offset_seconds=second, **decision))
                if decision["chosen_source"] is not None and first_commit is None:
                    first_commit = dict(offset_seconds=second, **decision)
            expected = truth[case.case_id]["source"]
            chosen = decision["chosen_source"]
            rows.append(
                {
                    "episode_id": case.case_id,
                    "world": world,
                    "expected_source": expected,
                    "is_fault": truth[case.case_id]["is_fault"],
                    "layout": truth[case.case_id]["design"],
                    "layout_split": "structural_holdout"
                    if truth[case.case_id]["design"] == HOLDOUT_LAYOUT
                    else "reference",
                    "chosen_source": chosen,
                    "correct": chosen == expected,
                    "wrong": chosen is not None and chosen != expected,
                    "undecided": chosen is None,
                    "commit_seconds": second if chosen else None,
                    "additional_physical_measurements": 0,
                    "events": events,
                    "earliest_threshold_commit": first_commit,
                    "earliest_correct": bool(
                        first_commit and first_commit["chosen_source"] == expected
                    ),
                    "reference_policy": "all_received_physical_channels_through_deadline",
                }
            )
    write_json(Path(args.output) / "automatic" / f"{args.group}.json", rows)
