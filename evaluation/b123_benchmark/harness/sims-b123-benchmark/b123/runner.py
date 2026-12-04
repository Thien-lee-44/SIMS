"""Run every planned cell, retain failures and resume saved model responses."""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from . import NATIVE_PACKAGE_ROOT, SOURCE_ROOT
from .analysis import export_analysis
from .common import (
    as_object,
    digest,
    file_digest,
    read_json,
    redact,
    utc_now,
    write_json,
)
from .dataset import load_cases, validate_dataset
from .provider import RecordedTransport, SpendBook
from .scoring import SETTLED_FAILURE_STATUSES, score_run
from .selection import load_selection, validate_selection
from .settings import Credentials, MissingApiTokenError, read_environment, read_settings

SETTLED = SETTLED_FAILURE_STATUSES | {"completed"}


def _records(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise TypeError("Expected a list of records")
    return [as_object(item) for item in value]


def source_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for folder in ("b123", "upstream", "data"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = file_digest(path)
    for path in sorted(NATIVE_PACKAGE_ROOT.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
            if not path.resolve().is_relative_to(NATIVE_PACKAGE_ROOT):
                raise ValueError("A native source file resolves outside the selected package")
            files["native/" + path.relative_to(SOURCE_ROOT).as_posix()] = file_digest(path)
    return files


def native_source_identity(sources: dict[str, str]) -> dict[str, object]:
    files = {name: value for name, value in sources.items() if name.startswith("native/")}
    if not files:
        raise ValueError("The selected native source manifest is empty")
    return {"source_root": str(SOURCE_ROOT), "package_root": str(NATIVE_PACKAGE_ROOT),
            "source_files_sha256": digest(files), "file_count": len(files)}


def prepare(root: Path, work: Path) -> dict[str, object]:
    validate_dataset(root)
    validate_selection(root)
    settings = read_settings(root)
    selection = as_object(load_selection(root), "case selection")
    sources = source_files(root)
    native_source = native_source_identity(sources)
    identity = {"settings": settings, "source_files": sources, "native_source": native_source}
    identity_hash = digest(identity)
    path = work / "plan.json"
    if path.exists():
        saved = as_object(read_json(path))
        if saved.get("identity_hash") != identity_hash:
            raise ValueError("Code, inputs or settings changed. Use a new output folder; existing runs were kept")
        return saved
    work.mkdir(parents=True, exist_ok=True)
    selected_ids = set(cast(list[str], selection["case_ids"]))
    pilot_ids = cast(list[str], selection["pilot_case_ids"])
    if len(pilot_ids) != 6 or len(set(pilot_ids)) != 6 or not set(pilot_ids).issubset(selected_ids):
        raise ValueError("The pilot needs six distinct selected development cases")
    entries = [entry for entry in _records(as_object(read_json(root / "data" / "manifest.json"))["cases"])
               if entry["case_id"] in selected_ids]
    if len(entries) != 72 or Counter(str(entry["split"]) for entry in entries) != {
        "development": 24, "holdout": 48,
    }:
        raise ValueError("The plan needs 24 development cases and 48 evaluation cases")
    if any(entry["split"] != "development" for entry in entries if entry["case_id"] in pilot_ids):
        raise ValueError("The paid pilot must not use evaluation cases")
    jobs: list[dict[str, object]] = []
    seed = cast(int, settings["order_seed"])
    repetitions_by_split = as_object(settings["repetitions_by_split"])
    for split_index, split in enumerate(("development", "holdout")):
        selected = [entry for entry in entries if entry["split"] == split]
        repeat_count = cast(int, repetitions_by_split[split])
        for repetition in range(1, repeat_count + 1):
            shuffled = selected.copy()
            random.Random(seed + split_index * 100 + repetition).shuffle(shuffled)
            for index, entry in enumerate(shuffled):
                common_hash = digest({
                    "identity_hash": identity_hash,
                    "input_sha256": entry["input_sha256"],
                    "answer_sha256": entry["answer_sha256"],
                    "case_id": entry["case_id"],
                    "repetition_index": repetition,
                })
                configurations = ["B1", "B2", "B3"]
                shift = (index + repetition - 1) % 3
                configurations = configurations[shift:] + configurations[:shift]
                for configuration in configurations:
                    job: dict[str, object] = {
                        "case_id": entry["case_id"], "base_id": entry["base_id"],
                        "split": split, "family": entry["family"], "condition": entry["condition"],
                        "configuration": configuration, "repetition_index": repetition,
                        "input_path": entry["input_path"], "answer_path": entry["answer_path"],
                        "comparison_inputs_hash": common_hash,
                    }
                    job["config_hash"] = digest({"common": common_hash, "configuration": configuration})
                    job["run_id"] = "run-" + digest(job)[:32]
                    jobs.append(job)
    # Pilot cells are part of the same study and retain their run IDs in full.
    pilot_order = {case_id: index for index, case_id in enumerate(pilot_ids)}
    jobs.sort(key=lambda job: (0, pilot_order[str(job["case_id"])])
              if job["case_id"] in pilot_order else (1, 0))
    if len(jobs) != 360:
        raise ValueError("The selected study must contain exactly 360 paired workflow runs")
    plan: dict[str, object] = {
        "study_id": settings["study_id"], "created_at": utc_now(),
        "identity_hash": identity_hash, "identity": identity,
        "planned_runs": len(jobs), "base_count": 24, "case_count": 72,
        "corpus_case_count": 144, "repetitions": settings["repetitions"],
        "repetitions_by_split": repetitions_by_split,
        "planned_runs_by_split": {"development": 72, "holdout": 288},
        "pilot_case_ids": pilot_ids, "planned_pilot_runs": len(pilot_ids) * 3,
        "jobs": jobs,
        "order_policy": "pilot_then_remaining_development_then_evaluation_rotated_configuration_order",
        "seed_policy": "schedule_seed_only_no_provider_sampling_seed",
        "reference_answers_sent_to_model": False,
        "response_source": "real_provider_only",
    }
    write_json(path, plan)
    write_json(work / "settings.json", settings)
    write_json(work / "source_hashes.json", sources)
    write_json(work / "native_source.json", native_source)
    return plan


@contextmanager
def study_lock(work: Path) -> Iterator[None]:
    try:
        import fcntl
    except ImportError:
        raise RuntimeError("Run this package on Linux or in WSL using Run.ps1") from None
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".running.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is using this result folder") from None
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()))
            handle.flush()
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _result_path(work: Path, job: dict[str, object]) -> Path:
    return work / "runs" / str(job["run_id"]) / "result.json"


def _unfinished(job: dict[str, object]) -> dict[str, object]:
    return {**job, "execution_status": "not_run", "candidate_output": None,
            "candidate_accepted": None, "native_validation_passed": None,
            "acceptance_outcome": None, "usage": {}, "duration_ms": None}


def _saved_result(work: Path, job: dict[str, object]) -> dict[str, object]:
    path = _result_path(work, job)
    result = as_object(read_json(path)) if path.exists() else _unfinished(job)
    if any(result.get(key) != job[key] for key in (
        "run_id", "comparison_inputs_hash", "configuration", "repetition_index",
    )):
        raise ValueError("A saved run does not match its planned cell")
    return result


def _technical_failure(result: dict[str, object]) -> bool:
    # Budget checks and pre-generation provider pauses leave the same attempt
    # unfinished. The transport decides whether its recorded calls can resume.
    if result.get("execution_status") in {"budget_stop", "interrupted"}:
        return False
    return (result.get("execution_status") in SETTLED_FAILURE_STATUSES
            or result.get("native_validation_passed") is False
            or bool(result.get("evidence_review_validation_errors"))
            or bool(result.get("runtime_errors")))


def _error_items(result: dict[str, object]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for error in _records(result.get("runtime_errors", [])):
        for violation in _records(error.get("violations", [])):
            items.append({**violation, **{key: error.get(key) for key in (
                "stage", "role_id", "call_id", "proposal_index", "exception_type",
            )}})
    for key in ("validation_violations", "acceptance_violations",
                "evidence_review_validation_errors", "provider_errors"):
        for error in _records(result.get(key, [])):
            items.append({"source": key, **error})
    if not items and result.get("failure_class"):
        items.append({"code": result["failure_class"], "loc": [], "stage": "run"})
    return items


def _failure_summary(result: dict[str, object]) -> dict[str, object]:
    return {key: result.get(key) for key in (
        "run_id", "case_id", "configuration", "repetition_index", "execution_status",
        "failure_code", "failure_class",
    )} | {"errors": _error_items(result)}


def _recorded_responses(work: Path, job: dict[str, object]) -> int:
    """Count actual saved successful provider HTTP responses, not test adapters."""
    folder = work / "runs" / str(job["run_id"]) / "http"
    count = 0
    for path in sorted(folder.glob("call_*.json")):
        value = as_object(read_json(path))
        response = value.get("response")
        if value.get("http_status") == 200 and isinstance(response, dict) and response.get("id"):
            count += 1
    return count


def pilot_status(work: Path, plan: dict[str, object] | None = None) -> dict[str, object]:
    plan = plan or as_object(read_json(work / "plan.json"))
    pilot_ids = set(cast(list[str], plan["pilot_case_ids"]))
    jobs = [job for job in _records(plan["jobs"]) if job["case_id"] in pilot_ids]
    rows = [_saved_result(work, job) for job in jobs]
    failures = [_failure_summary(row) for row in rows if _technical_failure(row)]
    completed = [row for row in rows if row.get("execution_status") == "completed"]
    real_responses = {str(job["run_id"]): _recorded_responses(work, job) for job in jobs}
    checked = [row for row in completed if row.get("native_validation_passed") is True
               and not _technical_failure(row) and real_responses[str(row["run_id"])] > 0]
    state = "failed" if failures else "passed" if jobs and len(checked) == len(jobs) else "not_finished"
    return {
        "status": state, "planned_runs": len(jobs), "completed_runs": len(completed),
        "runs_with_native_checks_and_real_responses": len(checked),
        "recorded_provider_responses": sum(real_responses.values()),
        "failures": failures, "case_ids": list(plan["pilot_case_ids"]),
        "semantic_correctness_claimed": False,
        "criterion": "all_pilot_cells_complete_with_native_validation_and_saved_real_provider_responses",
    }


def summarize(root: Path, work: Path) -> dict[str, object]:
    plan = as_object(read_json(work / "plan.json"))
    settings = as_object(read_json(work / "settings.json"))
    # A summary cannot attach current answers to results from different source bytes.
    if source_files(root) != as_object(read_json(work / "source_hashes.json")):
        raise ValueError("Source files changed; use the original package to summarize these runs")
    cases = {case["case_id"]: case for case in load_cases(root)}
    rows: list[dict[str, object]] = []
    for job in _records(plan["jobs"]):
        result = _saved_result(work, job)
        answer = as_object(read_json(root / str(job["answer_path"])))
        rows.append(score_run(cases[str(job["case_id"])], answer, result))
    evaluation = as_object(settings["evaluation"])
    progress = export_analysis(rows, work / "summary",
                               bootstrap_samples=cast(int, evaluation["bootstrap_samples"]),
                               bootstrap_seed=cast(int, evaluation["bootstrap_seed"]))
    from .plots import draw_figures
    progress["figures"] = draw_figures(work / "summary")
    return progress


def status(work: Path) -> dict[str, object]:
    plan = as_object(read_json(work / "plan.json"))
    counts: Counter[str] = Counter()
    by_split: dict[str, Counter[str]] = {"development": Counter(), "holdout": Counter()}
    failures: list[dict[str, object]] = []
    for job in _records(plan["jobs"]):
        result = _saved_result(work, job)
        counts[str(result["execution_status"])] += 1
        by_split[str(job["split"])][str(result["execution_status"])] += 1
        if _technical_failure(result):
            failures.append(_failure_summary(result))
    spending_path = work / "spending.json"
    spending = as_object(read_json(spending_path)) if spending_path.exists() else {}
    return {"planned_runs": plan["planned_runs"], "case_count": plan["case_count"],
            "repetitions_by_split": plan["repetitions_by_split"],
            "counts": dict(counts), "counts_by_split": {key: dict(value) for key, value in by_split.items()},
            "technical_failures": failures, "pilot": pilot_status(work, plan),
            "accounted_upper_usd": spending.get("accounted_upper_usd", 0),
            "allowance_usd": spending.get("allowance_usd"), "source_commit": as_object(
                as_object(plan["identity"])["settings"])["source_commit"]}


def _runner_error(error: Exception) -> dict[str, object]:
    from incident_platform.contracts.errors import ArtifactRejectedError, violations_from_pydantic
    from pydantic import ValidationError

    if isinstance(error, ArtifactRejectedError):
        violations = as_object(error.to_dict()).get("violations", [])
    elif isinstance(error, ValidationError):
        violations = [item.to_dict() for item in violations_from_pydantic(error)]
    else:
        violations = [{"code": type(error).__name__, "loc": [],
                       "message": "The workflow raised an unexpected error; the result was retained."}]
    return {"stage": "workflow_execution", "role_id": None, "call_id": None,
            "proposal_index": None, "exception_type": type(error).__name__, "violations": violations}


async def _run_job(
    root: Path, work: Path, job: dict[str, object], settings: dict[str, object],
    credentials: Credentials, spending: SpendBook,
) -> tuple[dict[str, object], str | None]:
    from .runtime import execute

    run_id = str(job["run_id"])
    directory = work / "runs" / run_id
    path = directory / "result.json"
    previous = as_object(read_json(path)) if path.exists() else {}
    previous_duration = previous.get("duration_ms")
    duration = float(previous_duration) if isinstance(previous_duration, (int, float)) else 0.0
    result = {**_unfinished(job), "execution_status": "in_progress",
              "started_at": previous.get("started_at", utc_now()),
              "last_process_started_at": utc_now(), "usage_scope": "same_attempt_durable_replay",
              "estimated_cost_basis": settings["accounting"]}
    write_json(path, result)
    case = as_object(read_json(root / str(job["input_path"])))
    # Only the checked cutoff input reaches execute; answers and future timelines do not.
    write_json(directory / "input.json", case)
    transport = RecordedTransport(directory=directory / "http", run_id=run_id,
                                  settings=settings, spending=spending, token=credentials.token)
    started = time.monotonic()
    failure_class: str | None = None
    try:
        limits = as_object(settings["limits"])
        async with asyncio.timeout(cast(float, limits["run_timeout_seconds"])):
            observed = await execute(case, str(job["configuration"]),
                                     cast(int, job["repetition_index"]), run_id,
                                     settings, transport, api_token=credentials.token)
        result.update(observed)
        if result.get("execution_status") == "completed" and result.get("evidence_review_validation_errors"):
            result["execution_status"] = "invalid_output"
            result["failure_code"] = "evidence_review_invalid"
        if isinstance(result.get("failure_code"), str):
            failure_class = str(result["failure_code"])
        result.update({key: job[key] for key in (
            "run_id", "case_id", "base_id", "configuration", "repetition_index",
            "comparison_inputs_hash", "config_hash", "split", "condition", "family",
        )})
    except TimeoutError:
        result["execution_status"] = "timeout"
        failure_class = "run_timeout"
    except asyncio.CancelledError:
        result["execution_status"] = "interrupted"
        failure_class = "process_interrupted"
        raise
    # Keep typed native violations, but never dump exception inputs or credentials.
    except Exception as error:  # noqa: BLE001
        result["execution_status"] = "failed"
        failure_class = type(error).__name__
        result["runtime_errors"] = [*_records(result.get("runtime_errors", [])), _runner_error(error)]
    finally:
        if transport.stop_reason == "budget_limit":
            result["execution_status"] = "budget_stop"
        elif transport.stop_reason in {"input_count_failed", "authentication_or_access", "rate_or_account_limit"} or (
            transport.stop_reason is not None and transport.stop_reason.startswith("input_count_http_")
        ):
            result["execution_status"] = "interrupted"
        if result.get("execution_status") == "in_progress":
            result["execution_status"] = "failed"
            failure_class = "runtime_returned_no_status"
        result["failure_class"] = transport.stop_reason or failure_class or result.get("failure_class")
        result["provider_errors"] = [*_records(previous.get("provider_errors", [])), *transport.failure_details]
        existing_usage = as_object(result.get("usage", {}))
        result["usage"] = {**existing_usage, **transport.usage()}
        result["duration_ms"] = duration + (time.monotonic() - started) * 1000
        result["finished_at"] = utc_now()
        write_json(path, redact(result, credentials.token))
    return result, transport.stop_reason


async def run_all(
    root: Path, work: Path, *, pilot: bool = False,
    limit: int | None = None, continue_after_failure: bool = False,
) -> dict[str, object]:
    if pilot and continue_after_failure:
        raise ValueError("The paid pilot always stops at the first technical failure")
    with study_lock(work):
        plan = prepare(root, work)
        command: dict[str, object] = {
            "mode": "pilot" if pilot else "full", "started_at": utc_now(),
            "identity_hash": plan["identity_hash"], "response_source": "real_provider_only",
            "continue_after_failure": continue_after_failure,
            "newly_executed_runs": 0, "command_status": "in_progress", "command_exit_code": 0,
        }
        try:
            credentials = read_environment(root)
        except MissingApiTokenError:
            command.update(command_status="blocked_missing_api_token", command_exit_code=2,
                           reason="API_TOKEN is empty. No model request was sent.")
            command["finished_at"] = utc_now()
            command["run_status"] = status(work)
            write_json(work / "last_command.json", command)
            return command
        settings = as_object(read_json(work / "settings.json"))
        spending = SpendBook(work / "spending.json", settings, credentials.budget_usd)
        spending.save()
        executed = 0
        all_jobs = _records(plan["jobs"])
        pilot_ids = set(cast(list[str], plan["pilot_case_ids"]))
        jobs = [job for job in all_jobs if job["case_id"] in pilot_ids] if pilot else all_jobs
        saved_failures = [result for job in jobs if _technical_failure(result := _saved_result(work, job))]
        if saved_failures and not continue_after_failure:
            command.update(command_status="blocked_saved_failure", command_exit_code=1,
                           reason="A saved failed run remains in the plan. No failed run was retried.",
                           first_failure=_failure_summary(saved_failures[0]))
            command["finished_at"] = utc_now()
            command["run_status"] = status(work)
            write_json(work / "last_command.json", redact(command, credentials.token))
            return command
        command["requested_runs"] = len(jobs)
        write_json(work / "last_command.json", command)
        for index, job in enumerate(jobs, 1):
            path = _result_path(work, job)
            if path.exists() and as_object(read_json(path)).get("execution_status") in SETTLED:
                continue
            print(f"[{index}/{len(jobs)}] {job['case_id']} {job['configuration']} repeat={job['repetition_index']}", flush=True)
            result, stopped = await _run_job(root, work, job, settings, credentials, spending)
            executed += 1
            print(f"  {result['execution_status']} | accounted USD {spending.used:.4f}/{credentials.budget_usd:.2f}", flush=True)
            for error in _error_items(result)[:5]:
                location = error.get("loc", [])
                print(f"  {error.get('code', 'error')} at {location}", flush=True)
            if stopped is not None:
                command.update(command_status="paused_provider_or_budget", command_exit_code=1,
                               stop_reason=stopped, first_failure=_failure_summary(result))
                print(f"Paused: {stopped}. Saved results and spending were kept.", flush=True)
                break
            if _technical_failure(result) and not continue_after_failure:
                command.update(command_status="paused_technical_failure", command_exit_code=1,
                               first_failure=_failure_summary(result))
                print("Paused at the first technical failure. Inspect its saved error details.", flush=True)
                break
            if limit is not None and executed >= limit:
                command["command_status"] = "paused_requested_limit"
                break
        command["newly_executed_runs"] = executed
        run_status = status(work)
        if command["command_status"] == "in_progress":
            rows = [_saved_result(work, job) for job in jobs]
            if any(_technical_failure(row) for row in rows):
                command.update(command_status="finished_with_failures", command_exit_code=1)
            elif all(row["execution_status"] == "completed" for row in rows):
                command["command_status"] = "completed"
            else:
                command.update(command_status="not_finished", command_exit_code=1)
        if pilot and command["command_status"] == "completed" and as_object(run_status["pilot"])["status"] != "passed":
            command.update(command_status="pilot_not_verified", command_exit_code=1)
        command["run_status"] = run_status
        command["finished_at"] = utc_now()
        write_json(work / "last_command.json", redact(command, credentials.token))
        # Summaries describe only saved real runs; unexecuted cells stay unknown.
        if any(_result_path(work, job).exists() for job in all_jobs):
            command["summary"] = summarize(root, work)
            write_json(work / "last_command.json", redact(command, credentials.token))
        return command
