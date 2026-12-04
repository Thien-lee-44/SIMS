"""Run the real-model study and report its saved results."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import zipfile
from pathlib import Path

from . import PACKAGE_ROOT
from .common import file_digest, utc_now
from .dataset import validate_dataset
from .runner import prepare, run_all, status, summarize
from .selection import load_selection, validate_selection
from .settings import read_environment, read_settings


def doctor() -> dict[str, object]:
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Use Python 3.12 for the supplied dependency lock and source copy")
    settings = read_settings(PACKAGE_ROOT)
    data = validate_dataset(PACKAGE_ROOT)
    selection = validate_selection(PACKAGE_ROOT)
    credentials = read_environment(PACKAGE_ROOT, require_token=False)
    from .runtime import execute
    if not callable(execute):
        raise TypeError("The native workflow adapter cannot be imported")
    return {"python": sys.version.split()[0], "source_commit": settings["source_commit"],
            "model": settings["model"], "dataset": data,
            "selection": selection, "repetitions_by_split": settings["repetitions_by_split"],
            "planned_runs": 360, "planned_evaluation_runs": 288,
            "pilot_runs": len(load_selection(PACKAGE_ROOT)["pilot_case_ids"]) * 3,
            "api_token_present": bool(credentials.token), "budget_usd": credentials.budget_usd,
            "paid_requests_sent": 0, "model_execution_verified": False,
            "scope": "installation_and_input_validation_only"}


def export_results(work: Path, destination: Path | None) -> Path:
    summarize(PACKAGE_ROOT, work)
    target = destination or work.parent / f"{work.name}-results.zip"
    if target.exists():
        raise ValueError("Export path already exists. Choose a new --zip path")
    if work.resolve() in target.resolve().parents:
        raise ValueError("Save the ZIP outside its own result directory")
    allowed = {".json", ".csv", ".jsonl", ".md", ".svg", ".pdf", ".png"}
    paths = [path for path in sorted(work.rglob("*")) if path.is_file()
             and not path.is_symlink() and path.suffix in allowed]
    manifest = {"created_at": utc_now(), "source_commit": read_settings(PACKAGE_ROOT)["source_commit"],
                "files": {path.relative_to(work).as_posix(): file_digest(path) for path in paths},
                "includes_credentials": False}
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, "results/" + path.relative_to(work).as_posix())
        archive.writestr("export_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        for folder in ("data", "config", "docs"):
            for path in sorted((PACKAGE_ROOT / folder).rglob("*")):
                if path.is_file() and not path.is_symlink() and path.suffix in {".json", ".csv", ".md"}:
                    archive.write(path, "protocol/" + path.relative_to(PACKAGE_ROOT).as_posix())
    return target


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description="SIMS B1–B3: 72 selected cases, 360 real workflow runs")
    commands = command.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check installation and inputs; no model requests")
    for name in ("prepare", "pilot", "full", "status", "summarize", "export"):
        item = commands.add_parser(name)
        item.add_argument("--out", type=Path, default=PACKAGE_ROOT / "results" / "full")
        if name == "full":
            item.add_argument("--limit", type=int, help="Stop after this many newly executed cells")
            item.add_argument("--continue-after-failure", action="store_true",
                              help="Keep failed cells and continue other cells; never retry or repair failures")
        if name == "export":
            item.add_argument("--zip", type=Path, dest="zip_path")
    return command


def main() -> int:
    args = parser().parse_args()
    try:
        if args.command == "doctor":
            result: object = doctor()
        elif args.command == "prepare":
            plan = prepare(PACKAGE_ROOT, args.out)
            result = {key: plan[key] for key in ("planned_runs", "base_count", "case_count",
                      "repetitions_by_split", "planned_pilot_runs", "identity_hash")}
        elif args.command in {"pilot", "full"}:
            limit = getattr(args, "limit", None)
            if limit is not None and limit < 1:
                raise ValueError("--limit must be positive")
            result = asyncio.run(run_all(PACKAGE_ROOT, args.out, pilot=args.command == "pilot", limit=limit,
                                         continue_after_failure=getattr(args, "continue_after_failure", False)))
        elif args.command == "status":
            result = status(args.out)
        elif args.command == "summarize":
            result = summarize(PACKAGE_ROOT, args.out)
        else:
            result = {"zip": str(export_results(args.out, args.zip_path))}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command in {"pilot", "full"}:
            return int(result["command_exit_code"])
        return 0
    except KeyboardInterrupt:
        print("Stopped. Completed calls and records were kept; use the same full command to continue.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, RuntimeError, OSError) as error:
        # These messages are built by this package; provider bodies never appear here.
        print(f"Cannot continue: {error}", file=sys.stderr)
        return 2
