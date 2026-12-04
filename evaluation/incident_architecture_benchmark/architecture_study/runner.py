"""Durable single-worker entry point; decisions are never re-rolled."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import ValidationError

from .budget import MAX_PLAN_COST, PICO_USD, STUDY_COST_LIMIT, TOTAL_EPISODES, Ledger
from .inputs import STAGE_COUNT
from .json_io import (
    digest,
    integer_value,
    loads,
    object_map,
    read,
    replace_progress,
    write_new,
)
from .plan import verify_plan
from .provider import (
    MODEL,
    STANDARD_SERVICE_TIER,
    Provider,
    ProviderError,
    credentials,
    output_text,
)
from .workflow import Arm, build_request, initial_memory, response_model


class Command(StrEnum):
    CHECK = "check"
    RUN = "run"


class StageStatus(StrEnum):
    VALID = "valid"
    OUTPUT_LIMIT = "output_limit"
    PROVIDER_INCOMPLETE = "provider_incomplete"
    MISSING_OUTPUT = "missing_output"
    MALFORMED_OUTPUT = "malformed_output"


def verify_loaded_sources(file_hashes: Mapping[str, str]) -> None:
    package = Path(__file__).resolve().parent
    for source in sorted(package.glob("*.py")):
        name = f"architecture_study/{source.name}"
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if file_hashes.get(name) != actual:
            raise ValueError(f"Loaded code differs from the approved plan: {name}")


def stage_result(receipt: dict[str, object], arm: Arm, stage: int) -> dict[str, object]:
    body = object_map(receipt["response"])
    text = output_text(receipt)
    status = StageStatus.VALID
    parsed = None
    errors = []
    if body.get("status") != "completed":
        status = (
            StageStatus.OUTPUT_LIMIT
            if object_map(body.get("incomplete_details") or {}).get("reason")
            == "max_output_tokens"
            else StageStatus.PROVIDER_INCOMPLETE
        )
    elif not text:
        status = StageStatus.MISSING_OUTPUT
    else:
        try:
            parsed = (
                response_model(arm, stage)
                .model_validate(loads(text))
                .model_dump(mode="json")
            )
        except (ValueError, ValidationError) as error:
            status = StageStatus.MALFORMED_OUTPUT
            errors = [str(error)]
    return {
        "status": status,
        "parsed": parsed,
        "errors": errors,
        "raw_text": text,
        "elapsed_seconds": receipt["elapsed_seconds"],
        "provider_status": body.get("status"),
        "served_model": body.get("model"),
        "usage": body.get("usage"),
    }


def stage_duration(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or value < 0:
        raise ValueError("Saved stage duration must be a nonnegative number")
    return float(value)


def run(
    root: Path,
    stop_after: int | None,
    credential_path: Path | None,
    expected_plan_sha256: str,
) -> None:
    plan = verify_plan(root, expected_plan_sha256)
    verify_loaded_sources(plan.file_hashes)
    records = root / "records"
    records.mkdir(exist_ok=True)
    with (records / "worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another study worker is active") from error
        ledger = Ledger(records / "spending.sqlite", prior_record=plan.prior_record)
        ledger.assert_prior_unchanged()
        if ledger.unsettled():
            raise RuntimeError(
                "Unsettled call exists; do not repeat or resume automatically"
            )
        provider = Provider(credentials(credential_path), ledger, records / "http")
        run_start = time.monotonic()
        count = sum(
            (records / "episodes" / f"{row.episode_id}.json").exists()
            for row in plan.episodes
        )
        completed_at_start = count
        progress: dict[str, object] = {
            "pid": os.getpid(),
            "started_at": datetime.now(UTC).isoformat(),
            "plan_sha256": plan.sha256,
            "saved_episodes": count,
            "total_episodes": TOTAL_EPISODES,
            "phase": "starting",
            "budget": ledger.summary(),
        }
        replace_progress(records / "progress.json", progress)
        try:
            for episode in plan.episodes:
                episode_id = episode.episode_id
                destination = records / "episodes" / (episode_id + ".json")
                existing_episode = destination.exists()
                if (
                    not existing_episode
                    and stop_after is not None
                    and count - completed_at_start >= stop_after
                ):
                    break
                arm = episode.arm
                document = plan.source_for(episode)
                memory = initial_memory(arm)
                stages: list[dict[str, object]] = []
                for stage in range(1, STAGE_COUNT + 1):
                    call_id = f"{episode_id}-stage-{stage}"
                    saved = records / "stages" / (call_id + ".json")
                    request = build_request(document, arm, stage, memory)
                    progress.update(
                        {
                            "phase": "request",
                            "episode_id": episode_id,
                            "stage": stage,
                            "updated_at": datetime.now(UTC).isoformat(),
                            "budget": ledger.summary(),
                        }
                    )
                    replace_progress(records / "progress.json", progress)
                    receipt_file = records / "http" / (call_id + ".response.json")
                    if not receipt_file.exists():
                        if saved.exists() or existing_episode:
                            raise ValueError(
                                "Saved result is missing its provider receipt"
                            )
                        provider.generate(call_id, request)
                    receipt = ledger.verify_receipt(
                        call_id, digest(request), receipt_file
                    )
                    body = object_map(receipt["response"])
                    if (
                        body.get("model") != MODEL
                        or body.get("service_tier") != STANDARD_SERVICE_TIER
                        or body.get("error")
                        or body.get("status") not in {"completed", "incomplete"}
                    ):
                        raise ProviderError(
                            "Saved provider result violates pinned settings or failed execution"
                        )
                    if (
                        body.get("status") == "incomplete"
                        and object_map(body.get("incomplete_details") or {}).get(
                            "reason"
                        )
                        != "max_output_tokens"
                    ):
                        raise ProviderError(
                            "Saved provider incompleteness is not output-limit exhaustion"
                        )
                    result: dict[str, object] = {
                        "episode_id": episode_id,
                        "stage": stage,
                        "request_hash": digest(request),
                        **stage_result(receipt, arm, stage),
                    }
                    if saved.exists():
                        if read(saved) != result:
                            raise ValueError(
                                "Saved stage differs from its exact provider response"
                            )
                    else:
                        write_new(saved, result)
                    stages.append(result)
                    if stage < STAGE_COUNT and result["status"] == StageStatus.VALID:
                        memory = object_map(result["parsed"])
                    model_record = records / "served-model.json"
                    if not model_record.exists():
                        write_new(model_record, {"model": result["served_model"]})
                    elif (
                        object_map(read(model_record))["model"]
                        != result["served_model"]
                    ):
                        raise ProviderError("Served model changed; stop comparison")
                summary: dict[str, object] = {
                    **episode.model_dump(mode="json"),
                    "stages": [s["status"] for s in stages],
                    "final_status": stages[-1]["status"],
                    "final_report": stages[-1]["parsed"],
                    "elapsed_seconds": sum(
                        stage_duration(s["elapsed_seconds"]) for s in stages
                    ),
                    "usage": {
                        "input_tokens": sum(
                            integer_value(object_map(s["usage"])["input_tokens"])
                            for s in stages
                        ),
                        "output_tokens": sum(
                            integer_value(object_map(s["usage"])["output_tokens"])
                            for s in stages
                        ),
                    },
                    "completed_at": datetime.now(UTC).isoformat(),
                }
                if existing_episode:
                    previous = object_map(read(destination))
                    summary["completed_at"] = previous["completed_at"]
                    if previous != summary:
                        raise ValueError(
                            "Saved episode differs from its verified stages"
                        )
                    continue
                write_new(destination, summary)
                count += 1
                progress.update(
                    {
                        "saved_episodes": count,
                        "phase": "episode_saved",
                        "updated_at": datetime.now(UTC).isoformat(),
                        "budget": ledger.summary(),
                        "elapsed_seconds": time.monotonic() - run_start,
                    }
                )
                replace_progress(records / "progress.json", progress)
                print(
                    f"saved {count}/{TOTAL_EPISODES} {episode_id} {summary['final_status']} upper_usd={ledger.exposure() / PICO_USD:.9f}",
                    flush=True,
                )
        except BaseException as error:
            progress.update(
                {
                    "phase": "stopped",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "budget": ledger.summary(),
                    "updated_at": datetime.now(UTC).isoformat(),
                }
            )
            replace_progress(records / "progress.json", progress)
            raise
        progress.update(
            {
                "phase": "completed" if count == TOTAL_EPISODES else "gate_complete",
                "budget": ledger.summary(),
                "updated_at": datetime.now(UTC).isoformat(),
            }
        )
        replace_progress(records / "progress.json", progress)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=tuple(Command))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--credential-file", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument(
        "--plan-sha256", help="Approved plan checksum, required for a paid run"
    )
    args = parser.parse_args()
    if args.command == Command.CHECK:
        plan = verify_plan(args.root, args.plan_sha256)
        verify_loaded_sources(plan.file_hashes)
        print(
            {
                "episodes": len(plan.episodes),
                "new_maximum_usd": MAX_PLAN_COST / PICO_USD,
                "combined_maximum_usd": (MAX_PLAN_COST + plan.prior_exposure_pico_usd)
                / PICO_USD,
                "hard_cap_usd": STUDY_COST_LIMIT / PICO_USD,
            }
        )
    else:
        if not args.plan_sha256:
            parser.error("run requires --plan-sha256 from the sealed launch record")
        run(args.root, args.stop_after, args.credential_file, args.plan_sha256)


if __name__ == "__main__":
    main()
