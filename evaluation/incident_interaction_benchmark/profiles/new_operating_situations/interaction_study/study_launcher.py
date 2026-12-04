"""Run the registered matched groups with one spending ledger. Preflight is offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, cast

from .contracts import Arm, CALL_RESERVE, MODEL_TURN_LIMIT, PICO_USD, write_json
from .expanded_environment import ExpandedEnvironment
from .expanded_evaluation import evaluate
from .ledger import LedgerError
from .runner import run_episode
from .shared_ledger import GROUP_CALL_LIMIT, GROUP_RESERVE, GroupStart, SharedLedger
from .transport import API_BASE_URL, BudgetedClient, NetworkAuthorization, open_network_gateway

WORKER_LIMIT = 6
CASES_PER_WORKER = 20
PRIOR_COST_PICO_USD = 989_063_762_500
AGGREGATE_CAP_PICO_USD = 6 * PICO_USD
GROUP_WAIT_LIMIT_SECONDS = 120
GROUP_WAIT_INTERVAL_SECONDS = 1
PROGRESS_NAME = "progress.json"
WRITE_LOCK = threading.Lock()


class PlanEpisode(TypedDict):
    episode_id: str
    case_key: str
    phase: str
    worker: int
    position_in_triplet: int
    arm: str
    world_file: str
    expected_file: str


class StudyPlan(TypedDict):
    files: dict[str, str]
    episodes: list[PlanEpisode]
    case_count: int
    episode_count: int
    model_turn_limit: int
    aggregate_cap_pico_usd: int
    prior_pico_usd: int


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    with WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".pending")
        with temporary.open("wb") as stream:
            stream.write(write_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def case_groups(rows: list[PlanEpisode]) -> dict[str, list[PlanEpisode]]:
    by_case: dict[str, list[PlanEpisode]] = {}
    for row in rows:
        by_case.setdefault(row["case_key"], []).append(row)
    return by_case


def verify_plan(root: Path) -> tuple[StudyPlan, str]:
    root = root.resolve()
    plan_bytes = (root / "manifest.json").read_bytes()
    plan = cast(StudyPlan, json.loads(plan_bytes))
    for name, recorded_hash in plan["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or checksum(path) != recorded_hash:
            raise ValueError("Saved source or case hash differs: " + name)
    episodes = plan["episodes"]
    case_count = WORKER_LIMIT * CASES_PER_WORKER
    episode_count = case_count * len(Arm)
    if (
        len(episodes) != episode_count or plan["episode_count"] != episode_count
        or len({row["episode_id"] for row in episodes}) != episode_count
        or plan["case_count"] != case_count
    ):
        raise ValueError("Episode coverage differs")
    by_case = case_groups(episodes)
    case_counts: Counter[int] = Counter()
    for case_rows in by_case.values():
        if (
            len(case_rows) != len(Arm) or {Arm(row["arm"]) for row in case_rows} != set(Arm)
            or len({row["worker"] for row in case_rows}) != 1
            or len({row["phase"] for row in case_rows}) != 1
            or [row["position_in_triplet"] for row in case_rows] != list(range(1, len(Arm) + 1))
            or len({row["world_file"] for row in case_rows}) != 1
            or len({row["expected_file"] for row in case_rows}) != 1
        ):
            raise ValueError("Matched triplet, case data, or worker order differs")
        case_counts[case_rows[0]["worker"]] += 1
    if len(by_case) != case_count or case_counts != dict.fromkeys(range(1, WORKER_LIMIT + 1), CASES_PER_WORKER):
        raise ValueError("Each of six workers requires twenty matched groups")
    for row in episodes:
        for field in ("world_file", "expected_file"):
            if row[field] not in plan["files"]:
                raise ValueError("Matched case data lacks a saved checksum")
    if (
        plan["model_turn_limit"] != MODEL_TURN_LIMIT
        or plan["prior_pico_usd"] != PRIOR_COST_PICO_USD
        or plan["aggregate_cap_pico_usd"] != AGGREGATE_CAP_PICO_USD
        or plan["prior_pico_usd"] + GROUP_RESERVE > plan["aggregate_cap_pico_usd"]
    ):
        raise ValueError("Plan call limit or aggregate budget differs from the registered values")
    return plan, hashlib.sha256(plan_bytes).hexdigest()


def read_case_file(root: Path, name: str, recorded_hash: str) -> dict[str, object]:
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Matched case data is outside the study directory")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != recorded_hash:
        raise ValueError("Matched case data changed after preflight")
    return cast(dict[str, object], json.loads(content))


def export_saved(root: Path, ledger: SharedLedger) -> None:
    with ledger.mutex:
        rows = list(ledger.db.execute("SELECT id,trace,evaluation FROM episodes WHERE status='done'"))
    for episode, trace, evaluation in rows:
        for suffix, value in [("trace", trace), ("evaluation", evaluation)]:
            path = root / "records" / (episode + "." + suffix + ".json")
            if path.exists() and path.read_bytes() != value:
                raise ValueError("Existing result differs from ledger")
            if not path.exists():
                atomic_json(path, json.loads(value))


def wait_for_group(ledger: SharedLedger, case: str, episodes: tuple[str, ...]) -> str:
    deadline = time.monotonic() + GROUP_WAIT_LIMIT_SECONDS
    while True:
        admission = ledger.begin_group(case, episodes)
        if admission != GroupStart.WAIT_FOR_SPACE:
            return admission.value
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "group_reservation_wait_expired"
        time.sleep(min(GROUP_WAIT_INTERVAL_SECONDS, remaining))


def launch(root: Path, plan: StudyPlan, manifest_hash: str, credential_file: Path, phase: str) -> dict[str, object]:
    root = root.resolve()
    ledger = SharedLedger(
        root / "records/ledger.sqlite3", manifest_hash, plan["aggregate_cap_pico_usd"], plan["prior_pico_usd"]
    )
    progress_lock = threading.Lock()
    worker_status: dict[int, dict[str, str]] = {}
    rows = [row for row in plan["episodes"] if phase == "all" or row["phase"] == phase]
    groups = case_groups(rows)

    def progress(worker: int | None = None, **update: str) -> None:
        with progress_lock:
            if worker is not None:
                worker_status[worker] = update
            atomic_json(root / "records" / PROGRESS_NAME, {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "pid": os.getpid(),
                "manifest_sha256": manifest_hash,
                "phase": phase,
                "worker_status": {str(worker_id): status for worker_id, status in worker_status.items()},
                **ledger.snapshot(),
            })

    def work(worker: int) -> None:
        authorization = NetworkAuthorization(manifest_hash, plan["aggregate_cap_pico_usd"], API_BASE_URL, True)
        gateway = None
        try:
            for case, group in groups.items():
                first = group[0]
                if first["worker"] != worker:
                    continue
                episodes = tuple(row["episode_id"] for row in group)
                progress(worker, status="waiting_for_group_reservation", case=case)
                admission = wait_for_group(ledger, case, episodes)
                if admission == GroupStart.FINISHED:
                    continue
                if admission != GroupStart.STARTED:
                    progress(worker, status=admission, case=case)
                    return
                world = read_case_file(root, first["world_file"], plan["files"][first["world_file"]])
                expected = read_case_file(root, first["expected_file"], plan["files"][first["expected_file"]])
                if gateway is None:
                    gateway = open_network_gateway(
                        manifest_hash, plan["aggregate_cap_pico_usd"], credential_file, authorization
                    )
                for row in group:
                    episode = row["episode_id"]
                    if not ledger.begin_episode(episode):
                        raise LedgerError("A newly reserved group already has a saved episode")
                    progress(worker, status="running_episode", case=case, episode=episode)
                    trace = run_episode(
                        ExpandedEnvironment(world), BudgetedClient(gateway, ledger, episode),
                        Arm(row["arm"]), execution_mode="provider",
                    )
                    trace["episode_id"] = episode
                    trace["manifest_sha256"] = manifest_hash
                    metric = evaluate(trace, expected)
                    if trace["status"] == "infrastructure_failure":
                        ledger.halt("Infrastructure failure; retain unresolved call costs")
                    ledger.finish_episode(episode, trace, metric)
                    atomic_json(root / "records" / (episode + ".trace.json"), trace)
                    atomic_json(root / "records" / (episode + ".evaluation.json"), metric)
                    if trace["status"] == "infrastructure_failure":
                        progress(worker, status="infrastructure_failure", case=case, episode=episode)
                        return
                    progress(worker, status="saved_episode", case=case, episode=episode)
            progress(worker, status="finished")
        except BaseException as error:
            ledger.halt("Worker stopped: " + type(error).__name__)
            atomic_json(root / "records" / ("worker-" + str(worker) + ".error.json"), {
                "type": type(error).__name__, "at_utc": datetime.now(timezone.utc).isoformat(),
            })
            progress(worker, status="failed", error_type=type(error).__name__)
        finally:
            if gateway is not None:
                gateway.close()

    try:
        export_saved(root, ledger)
        progress()
        with ThreadPoolExecutor(max_workers=WORKER_LIMIT) as pool:
            list(pool.map(work, range(1, WORKER_LIMIT + 1)))
        export_saved(root, ledger)
        progress()
        return {
            **ledger.snapshot(),
            "worker_status": {str(worker): status for worker, status in worker_status.items()},
        }
    finally:
        ledger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--phase", default="all")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--confirmed-manifest")
    parser.add_argument("--credential-file", type=Path)
    args = parser.parse_args()
    plan, digest = verify_plan(args.root)
    phases = Counter(row["phase"] for row in plan["episodes"])
    if args.phase not in ({"all"} | phases.keys()):
        parser.error("Phase is not present in this manifest")
    episode_count = len(plan["episodes"]) if args.phase == "all" else phases[args.phase]
    calls = episode_count * MODEL_TURN_LIMIT
    result: dict[str, object] = {
        "mode": "offline_preflight", "manifest_sha256": digest, "phase": args.phase,
        "episodes": episode_count, "workers": WORKER_LIMIT, "cases_per_worker": CASES_PER_WORKER,
        "episodes_by_phase": dict(phases),
        "maximum_generation_calls": calls, "maximum_token_counts": calls,
        "full_plan_unconstrained_new_upper_usd": calls * CALL_RESERVE / PICO_USD,
        "calls_per_matched_group": GROUP_CALL_LIMIT,
        "matched_group_reserve_pico_usd": GROUP_RESERVE,
        "prior_upper_usd": plan["prior_pico_usd"] / PICO_USD,
        "aggregate_cap_usd": plan["aggregate_cap_pico_usd"] / PICO_USD,
    }
    if args.live:
        if args.confirmed_manifest != digest or args.credential_file is None:
            parser.error("New payload, destination, cap approval, and exact manifest hash required")
        result = launch(args.root, plan, digest, args.credential_file, args.phase)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
