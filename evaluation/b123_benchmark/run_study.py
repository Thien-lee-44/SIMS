"""Run the checked study with a single writer and no repeated paid requests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from uuid import uuid4

from b123.common import as_object, digest, read_json, write_json
from b123.provider import SpendBook
from b123.runner import _run_job, study_lock
from b123.settings import Credentials, read_environment

from missing_action_rejection import classify_result as check_missing_action
from reference_scope import install_reference_scope
from saved_reply_checks import ResultKind
from study_inputs import HARNESS_PATH, MANIFEST_HASH, check_inputs
from verifier_original_evidence_rejection import classify_result as check_original_evidence

# The saved JSON contains provider and native result fields with different shapes.
Document = dict[str, Any]
CHECKED_CELL_KEYS = ("run_id", "case_id", "configuration", "comparison_inputs_hash",
                     "config_hash", "repetition_index", "split")


def check_run_folder(results: Path, allowance: float) -> None:
    """Require an explicit budget and a folder for this delivery's runs."""
    if not math.isfinite(allowance) or allowance <= 0:
        raise ValueError("Enter a positive finite spending limit in USD")
    if results.exists() and not (results / "study-run.json").is_file() and any(
        path.name != ".running.lock" for path in results.iterdir()
    ):
        raise ValueError("Choose a new run folder or a run folder created by this command")


def classify_result(result: Document, stopped: str | None, replies: list[Document]) -> tuple[str, str]:
    verdict = check_original_evidence(result, stopped, replies)
    if verdict == (ResultKind.STOP_REQUIRED, "error_outside_model_output_checks"):
        return check_missing_action(result, stopped, replies)
    return verdict


def check_paid_calls(results: Path, spending: SpendBook) -> None:
    """Bind every charge to saved request bytes, a reply and settled usage."""
    paths = {f"{path.parents[1].name}:{path.stem}": path
             for path in (results / "runs").glob("*/http/call_*.json")}
    if paths.keys() != spending.calls.keys():
        raise ValueError("Saved requests and charges differ. Review the run without sending another request.")
    for call_id, path in paths.items():
        charge = as_object(spending.calls[call_id])
        reply = as_object(read_json(path))
        response = as_object(reply.get("response"))
        usage = as_object(response.get("usage"))
        if (charge["status"] != "usage_reported" or reply["http_status"] != 200
                or not reply["finished_at"] or reply.get("failure") or response.get("error")
                or not response.get("id") or response.get("status") not in {"completed", "incomplete"}
                or charge["payload_hash"] != reply["payload_hash"]
                or reply["payload_hash"] != digest(reply["request"])
                or any(type(usage[key]) is not int or usage[key] < 0
                       or charge["usage"][key] != usage[key] for key in ("input_tokens", "output_tokens"))):
            raise ValueError("A previous charge lacks a matching completed receipt and usage")


def read_replies(path: Path) -> list[Document]:
    return [as_object(read_json(reply)) for reply in sorted((path / "http").glob("call_*.json"))]


async def run(root: Path, results: Path, allowance: float) -> Document:
    check_run_folder(results, allowance)
    plan, settings = check_inputs(root)
    harness = root / HARNESS_PATH
    with study_lock(results):
        check_run_folder(results, allowance)
        identity_path = results / "study-run.json"
        identity = {"manifest_sha256": MANIFEST_HASH, "settings_sha256": digest(settings),
                    "budget_usd": allowance}
        if identity_path.exists():
            saved = as_object(read_json(identity_path))
            if any(saved.get(key) != value for key, value in identity.items()):
                raise ValueError("This run folder uses a different plan, settings or spending limit")
            study_run_id = saved["study_run_id"]
        else:
            study_run_id = str(uuid4())
            write_json(identity_path, {**identity, "study_run_id": study_run_id})
            write_json(results / "settings.json", settings)
            write_json(results / "source_hashes.json", read_json(root / "source-files.json"))
        if (read_json(results / "settings.json") != settings
                or read_json(results / "source_hashes.json") != read_json(root / "source-files.json")):
            raise ValueError("Settings or checksums in the run folder changed")
        spending = SpendBook(results / "spending.json", settings, allowance)
        check_paid_calls(results, spending)
        if spending.used > allowance:
            raise ValueError("Saved charges exceed the spending limit")
        jobs = [row["job"] for row in plan["rows"]]
        known_ids = {job["run_id"] for job in jobs}
        if any(path.name not in known_ids for path in (results / "runs").glob("*")):
            raise ValueError("Run folder contains entries outside the study plan")
        previous_runs = []
        for job in jobs:
            directory = results / "runs" / job["run_id"]
            if not directory.exists():
                continue
            path = directory / "result.json"
            if not path.is_file():
                raise ValueError("Review the incomplete attempt before resuming")
            result = as_object(read_json(path))
            if (not result.get("finished_at") or any(result.get(key) != job[key] for key in CHECKED_CELL_KEYS)
                    or read_json(directory / "input.json") != read_json(harness / job["input_path"])):
                raise ValueError("Saved result identity or input does not match the plan")
            kind, reason = classify_result(result, None, read_replies(directory))
            if kind == ResultKind.STOP_REQUIRED:
                raise ValueError(f"Review the saved attempt before resuming: {reason}")
            previous_runs.append(job["run_id"])
        if len(previous_runs) == len(jobs):
            return {"study_run_id": study_run_id, "saved": len(jobs), "planned": len(jobs),
                    "accounted_upper_usd": spending.used, "stop_reason": None}
        environment = read_environment(harness)
        credentials = Credentials(token=environment.token, budget_usd=allowance)
        install_reference_scope()
        saved_count = len(previous_runs)
        stop_reason = None
        for job in jobs:
            if job["run_id"] in previous_runs:
                continue
            check_inputs(root)
            result, stopped = await _run_job(harness, results, job, settings, credentials, spending)
            directory = results / "runs" / job["run_id"]
            kind, reason = classify_result(result, stopped, read_replies(directory))
            check_paid_calls(results, spending)
            saved_count += 1
            if stopped or kind == ResultKind.STOP_REQUIRED or spending.used > allowance:
                stop_reason = stopped or reason
            progress = {"study_run_id": study_run_id, "run_id": job["run_id"],
                        "saved": saved_count, "planned": len(jobs), "result_kind": kind,
                        "reason": reason, "accounted_upper_usd": spending.used,
                        "stop_reason": stop_reason}
            write_json(results / "progress.json", progress)
            if stop_reason:
                return progress
        return {"study_run_id": study_run_id, "saved": saved_count, "planned": len(jobs),
                "accounted_upper_usd": spending.used, "stop_reason": stop_reason}
