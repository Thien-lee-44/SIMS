"""Run the observation study and optionally check separate report measurements."""

import argparse
import csv
import json
import multiprocessing
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, redirect_stdout
from importlib import import_module, metadata
from pathlib import Path
from typing import TypedDict, cast
from uuid import uuid4

from incident_platform.buildings.analysis import measurement_search

from .compare_results import (
    check_generated_inputs,
    compare_two_steps_with_report,
    compare_with_report,
)
from .depth_summary import summarize_depths
from .files import (
    Record,
    file_hash,
    make_run_folder,
    read_object,
    read_records,
    utc_now,
    write_json,
)
from .generate_data import generate_inputs
from .run_comparison import GroupInput, automatic, score
from .settings import (
    BOOTSTRAP_REPETITIONS,
    BOOTSTRAP_SEED,
    BUDGETS,
    DEFAULT_DEADLINE_SECONDS,
    DEFAULT_READ_COST,
    DEFAULT_REJECT_COST,
    DEFAULT_ROOM_WATCH_THRESHOLD,
    DEFAULT_SOURCE_CUTOFF,
    DEFAULT_WAIT_COST_PER_SECOND,
    DEPTH_HORIZONS,
    DEPTH_POLICIES,
    EPISODE_COUNT,
    POLICIES,
    SENSITIVITY_SOURCE_CUTOFF,
    WORLDS,
    World,
)
from .summary import PRIMARY_BUDGET, summarize_results

DEPENDENCIES = ("numpy", "scipy", "scikit-learn", "threadpoolctl")
REFERENCE_SETTINGS = "report_reference.json"
REFERENCE_CASES = "report_case_checks.csv"
REFERENCE_IDENTITY_FIELDS = ("result_kind", "episode_id", "world", "budget", "policy")


class ReportReference(TypedDict):
    path: str
    sha256: dict[str, str]


def check_report_reference(folder: Path) -> ReportReference:
    folder = folder.resolve()
    settings = read_object(folder / REFERENCE_SETTINGS)
    if settings.get("identity_fields") != list(REFERENCE_IDENTITY_FIELDS):
        raise ValueError("The report reference has different case identity fields.")
    quality_fields = settings.get("quality_fields")
    if not isinstance(quality_fields, dict) or set(quality_fields) != {"rows", "automatic"}:
        raise ValueError("The report reference needs method and automatic result fields.")
    for fields in quality_fields.values():
        if (
            not isinstance(fields, list)
            or not fields
            or any(not isinstance(field, str) or not field for field in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("Report result fields must be different nonempty names.")
    identities: set[tuple[str, ...]] = set()
    with (folder / REFERENCE_CASES).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        expected = {*REFERENCE_IDENTITY_FIELDS, "sha256"}
        if (
            reader.fieldnames is None
            or set(reader.fieldnames) != expected
            or len(reader.fieldnames) != len(expected)
        ):
            raise ValueError("The report case checks have different column names.")
        for row in reader:
            if None in row or any(not row.get(field) for field in expected):
                raise ValueError("A report case check has incomplete or extra values.")
            identity = tuple(row[field] for field in REFERENCE_IDENTITY_FIELDS)
            checksum = row["sha256"]
            if (
                identity[0] not in quality_fields
                or len(checksum) != 64
                or any(letter not in "0123456789abcdef" for letter in checksum)
                or identity in identities
            ):
                raise ValueError(
                    "A report case check has an invalid kind, checksum or repeated identity."
                )
            identities.add(identity)
    if not identities:
        raise ValueError("The report reference contains no case checks.")
    return {
        "path": str(folder),
        "sha256": {
            name: file_hash(folder / name) for name in (REFERENCE_SETTINGS, REFERENCE_CASES)
        },
    }


def compare_saved_results(
    results: Path, reference: ReportReference | None, output: Path, compare_depth: bool
) -> dict[str, object]:
    if reference is None:
        comparison: dict[str, object] = {
            "status": "not_requested",
            "all_quality_records_match": None,
            "expected_records": None,
            "actual_records": 0,
            "reason": "No external report reference was provided.",
        }
        write_json(output, comparison)
        return comparison
    folder = Path(reference["path"])
    for name, expected in reference["sha256"].items():
        if file_hash(folder / name) != expected:
            raise ValueError("A report reference file changed after the run started.")
    if compare_depth:
        return compare_two_steps_with_report(results, folder, output)
    return compare_with_report(results, folder, output)


def limit_numerical_threads() -> AbstractContextManager[object]:
    # The optional numerical library provides this context-manager interface.
    limits = import_module("threadpoolctl").threadpool_limits(limits=1)
    return cast(AbstractContextManager[object], limits)


def check_protocol(folder: Path) -> Record:
    protocol = read_object(folder / "protocol.json")
    settings = {
        "budgets": list(BUDGETS),
        "deadline_seconds": DEFAULT_DEADLINE_SECONDS,
        "source_cutoff": DEFAULT_SOURCE_CUTOFF,
        "sensitivity_source_cutoff": SENSITIVITY_SOURCE_CUTOFF,
        "room_watch_threshold": DEFAULT_ROOM_WATCH_THRESHOLD,
        "costs": {
            "wrong": 1.0,
            "unsure": DEFAULT_REJECT_COST,
            "point_read": DEFAULT_READ_COST,
            "wait_per_second": DEFAULT_WAIT_COST_PER_SECOND,
        },
    }
    for field, expected in settings.items():
        if protocol.get(field) != expected:
            raise ValueError(f"The report settings differ from the implementation: {field}")
    if set(protocol["worlds"]) != set(WORLDS):
        raise ValueError("The four observation conditions must match the report.")
    for name, (rho, missing) in WORLDS.items():
        saved = protocol["worlds"][name]
        if (saved["rho"], saved["missing_probability"]) != (rho, missing):
            raise ValueError(f"Observation settings differ: {name}")
    return protocol


def check_depth_plan(folder: Path) -> Record:
    plan = read_object(folder / "depth_plan.json")
    expected = {
        "policies": list(DEPTH_POLICIES),
        "horizons": {name: list(steps) for name, steps in DEPTH_HORIZONS.items()},
        "episodes": EPISODE_COUNT,
        "worlds": list(WORLDS),
        "budgets": list(BUDGETS),
        "primary_world": World.BASELINE,
        "primary_budget": PRIMARY_BUDGET,
        "comparison": "one_step minus two_steps",
        "analysis_status": "exploratory_after_report_results",
        "rotate_policy_order": True,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }
    for field, value in expected.items():
        if plan.get(field) != value:
            raise ValueError(f"The depth comparison settings differ: {field}")
    return plan


def code_details() -> dict[str, object]:
    package = Path(__file__).resolve().parent
    files = {path.name: file_hash(path) for path in sorted(package.glob("*.py"))}
    core_path = Path(measurement_search.__file__).resolve()
    files["measurement_search.py"] = file_hash(core_path)
    result = subprocess.run(
        ["git", "-C", str(package), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    commit = result.stdout.strip() if result.returncode == 0 else None
    return {
        "git_commit": commit,
        "commit_available": commit is not None,
        "source_sha256": files,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": {name: metadata.version(name) for name in DEPENDENCIES},
    }


def run_group(group: GroupInput) -> str:
    with (
        (group.output / f"{group.group}.log").open("x", encoding="utf-8") as log,
        redirect_stdout(log),
        limit_numerical_threads(),
    ):
        score(group)
        if group.policies == POLICIES:
            automatic(group)
    return group.group


def write_attempt_plan(data: Path, output: Path, policies: tuple[str, ...] = POLICIES) -> None:
    fields = ("result_kind", "episode_id", "world", "budget", "policy")
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for path in sorted((data / "cases").glob("*.json")):
            for case in read_records(path):
                for budget in BUDGETS:
                    for policy in policies:
                        writer.writerow(
                            {
                                "result_kind": "rows",
                                "episode_id": case["case_id"],
                                "world": case["world"],
                                "budget": budget,
                                "policy": policy,
                            }
                        )
                if policies == POLICIES:
                    writer.writerow(
                        {
                            "result_kind": "automatic",
                            "episode_id": case["case_id"],
                            "world": case["world"],
                            "budget": "all_received",
                            "policy": "all_received",
                        }
                    )


def run_study(
    inputs: Path,
    output: Path,
    jobs: int,
    data: Path | None,
    compare_depth: bool = False,
    *,
    reference: Path | None = None,
) -> dict[str, object]:
    if not 1 <= jobs <= 3:
        raise ValueError("Use one, two or three worker processes.")
    protocol = check_protocol(inputs)
    depth_plan = check_depth_plan(inputs) if compare_depth else None
    checked_reference = check_report_reference(reference) if reference is not None else None
    output = make_run_folder(output)
    run_id = str(uuid4())
    write_json(
        output / "run_started.json",
        {
            "run_id": run_id,
            "started_at": utc_now(),
            "status": "in_progress",
            "code": code_details(),
            "protocol_sha256": file_hash(inputs / "protocol.json"),
            "depth_plan": depth_plan,
            "depth_plan_sha256": file_hash(inputs / "depth_plan.json") if compare_depth else None,
            "report_reference": checked_reference,
            "planned_selector_records": EPISODE_COUNT
            * len(WORLDS)
            * len(BUDGETS)
            * len(DEPTH_POLICIES)
            if compare_depth
            else protocol["cohort"]["planned_selector_rows"],
            "planned_automatic_records": 0
            if compare_depth
            else protocol["cohort"]["repeated_world_rows"],
            "jobs": jobs,
            "numerical_library_threads_per_process": 1,
            "model_calls": 0,
        },
    )
    try:
        return finish_study(inputs, output, jobs, data, run_id, compare_depth, checked_reference)
    # Numerical worker libraries can fail with their own exception classes.
    except Exception as error:
        write_json(
            output / "run_failed.json",
            {
                "run_id": run_id,
                "failed_at": utc_now(),
                "status": "failed",
                "error_type": type(error).__name__,
                "message": "The comparison did not finish. Inspect the worker logs and completed attempt records.",
                "completed_group_files": sorted(
                    path.name for path in (output / "results" / "rows").glob("*.json")
                ),
            },
        )
        raise


def finish_study(
    inputs: Path,
    output: Path,
    jobs: int,
    data: Path | None,
    run_id: str,
    compare_depth: bool,
    reference: ReportReference | None,
) -> dict[str, object]:
    if data is None:
        data = output / "inputs"
        generate_inputs(inputs / "designs", data, inputs / "protocol.json")
    input_check = check_generated_inputs(data, inputs / "input_reference.json")
    write_json(output / "input_check.json", input_check)
    policies = DEPTH_POLICIES if compare_depth else POLICIES
    write_attempt_plan(data, output / "planned_attempts.csv", policies)
    results = output / "results"
    results.mkdir()
    groups = sorted(path.stem for path in (data / "cases").glob("*.json"))
    if len(groups) != 9:
        raise ValueError("The study needs all nine building and air-handler groups.")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
        work = [GroupInput(data, results, group, policies, compare_depth) for group in groups]
        for name in pool.map(run_group, work):
            print(json.dumps({"event": "group_complete", "group": name}), flush=True)
    if compare_depth:
        summary = summarize_depths(results, data, output / "summary")
    else:
        summary = summarize_results(
            results / "rows",
            data / "truth",
            output / "summary",
            inputs / "analysis_plan.json",
        )
    comparison = compare_saved_results(
        results, reference, output / "report_comparison.json", compare_depth
    )
    completed = {
        "run_id": run_id,
        "finished_at": utc_now(),
        "status": "completed",
        "all_quality_records_match": comparison["all_quality_records_match"],
        "report_comparison_status": comparison.get(
            "status", "matched" if comparison["all_quality_records_match"] else "different"
        ),
        "report_reference": reference,
        "groups_completed": len(groups),
        "records_compared": comparison["actual_records"],
        "code": code_details(),
        "input_check": input_check,
        "summary": summary,
    }
    write_json(output / "run_finished.json", completed)
    return comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("evaluation/appleworm"),
        help="Folder with study settings, three designs and generated-input checks.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser(
        "generate", help="Create the published physical and observation inputs."
    )
    generate.add_argument("--output", type=Path, required=True)
    run = commands.add_parser(
        "run", help="Generate inputs, run all methods and summarize the measurements."
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--jobs", type=int, default=3)
    run.add_argument(
        "--data", type=Path, help="Reuse generated inputs only after their content checks pass."
    )
    run.add_argument(
        "--reference", type=Path, help="Optionally check separate report reference files."
    )
    depth = commands.add_parser(
        "depth", help="Compare one-step and two-step policies on the same report inputs."
    )
    depth.add_argument("--output", type=Path, required=True)
    depth.add_argument("--jobs", type=int, default=3)
    depth.add_argument("--data", type=Path, help="Reuse checked report inputs.")
    depth.add_argument(
        "--reference",
        type=Path,
        help="Optionally check the two-step arm against separate report files.",
    )
    summary = commands.add_parser(
        "summarize", help="Rebuild CSV and JSON statistics from saved results."
    )
    summary.add_argument("--results", type=Path, required=True)
    summary.add_argument("--data", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser(
        "compare", help="Compare all case results with the report measurements."
    )
    compare.add_argument("--results", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument(
        "--reference", type=Path, required=True, help="Folder with separate report reference files."
    )
    args = parser.parse_args(argv)
    inputs = args.inputs.resolve()
    if args.command != "compare":
        check_protocol(inputs)
    if args.command == "generate":
        generate_inputs(inputs / "designs", args.output, inputs / "protocol.json")
        result = check_generated_inputs(args.output, inputs / "input_reference.json")
        write_json(args.output / "input_check.json", result)
    elif args.command == "run":
        result = run_study(inputs, args.output, args.jobs, args.data, reference=args.reference)
    elif args.command == "depth":
        result = run_study(
            inputs, args.output, args.jobs, args.data, compare_depth=True, reference=args.reference
        )
    elif args.command == "summarize":
        result = summarize_results(
            args.results / "rows",
            args.data / "truth",
            args.output,
            inputs / "analysis_plan.json",
        )
    else:
        reference = check_report_reference(args.reference)
        result = compare_saved_results(args.results, reference, args.output, compare_depth=False)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 2 if result.get("all_quality_records_match") is False else 0
