"""Choose pull request checks from the paths changed in the commit under test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import TypedDict

API = "apps/api/"
SOURCE = f"{API}src/incident_platform/"
API_TESTS = f"{API}tests/"
SIMULATION_TEST_DIR = "tests/simulation/"
DATABASE_TEST_DIR = "tests/database/"
JOBS = ("backend", "database", "frontend")

# Keep a few tests that show each part works through its normal entry points.
# Tests changed by a pull request are added to these files.
BACKEND_TESTS = {
    "api": (
        "api/test_health.py",
        "evidence/test_evidence_api.py",
        "evidence/test_evidence_ingestion.py",
        "experiment_runs/run_settings/test_runtime_credentials.py",
    ),
    "contracts": ("contracts/test_semantic_payload.py", "contracts/test_strict_json.py"),
    "state": ("state/test_state_transition.py", "state/test_rebuild_state_from_history.py"),
    "sources": (
        "digital_twin/test_digital_twin_context.py",
        "digital_twin/test_current_context_access.py",
        "sop/test_sop_evaluator.py",
        "sop/test_sop_location_access.py",
    ),
    "output": (
        "output/test_full_output_validation.py",
        "output/test_run_output_source_checks.py",
        "output/test_output_acceptance_with_run_settings.py",
    ),
    "roles": (
        "agents/test_adaptive_router.py",
        "agents/test_fixed_role_execution.py",
        "agents/test_adaptive_workflow.py",
    ),
    "experiments": (
        "experiment_runs/saved_runs/test_batch_checkpoint.py",
        "experiment_runs/saved_runs/test_archived_tool_call_checks.py",
        "experiment_runs/plans/test_run_ids_and_hashes.py",
        "experiment_runs/run_settings/test_shared_run_settings_checks.py",
        (
            "experiment_runs/run_settings/test_modal_raw_evidence_settings.py"
            "::test_text_only_run_saves_all_calls_and_rejected_outputs"
        ),
        (
            "inference/test_transformers_worker.py"
            "::test_model_installation_check_saves_invalid_output_and_unknown_cost"
        ),
    ),
    "logs": ("test_run_logs.py",),
    "inference": ("inference/test_inference_port.py",),
    "scenarios": ("scenario/test_run_end_to_end.py",),
    "buildings": (),
    "evaluation": (
        "evaluation/test_score_coverage.py",
        "evaluation/test_reviewed_answer_scoring.py",
    ),
}
BUILDING_TESTS = {
    f"{SIMULATION_TEST_DIR}test_boptest_check.py",
    f"{SIMULATION_TEST_DIR}test_building_scene.py",
    f"{SIMULATION_TEST_DIR}test_fan_commands.py",
}
DATABASE_TESTS_BY_AREA = {
    "buildings": ("test_building_observations.py",),
    "api": ("test_state_transactions.py",),
    "state": ("test_state_transactions.py", "test_save_incident_decisions.py"),
    "sources": ("test_role_tool_transactions.py", "test_workflow_source_reads_and_results.py"),
    "output": ("test_save_role_result.py", "test_workflow_source_reads_and_results.py"),
    "roles": ("test_role_tool_transactions.py", "test_workflow_source_reads_and_results.py"),
    "experiments": (
        "test_durable_batch_archive.py",
        "test_workflow_source_reads_and_results.py",
        "test_raw_and_state_model_comparison.py",
    ),
    "logs": ("test_read_logs_with_access_rules.py",),
    "inference": ("test_workflow_source_reads_and_results.py",),
}
API_DATABASE_TESTS = {
    f"{API_TESTS}persistence/test_migration_tables.py",
    f"{API_TESTS}persistence/test_transaction_cleanup.py",
}
CHECK_GROUPS_BY_AREA = {
    "agents": ("roles", "output"),
    "api": ("api",),
    "buildings": ("buildings",),
    "contracts": tuple(BACKEND_TESTS),
    "digital_twin": ("sources", "output"),
    "evaluation": ("evaluation", "output"),
    "evidence": ("api", "contracts", "state"),
    "experiment_runs": ("experiments", "roles"),
    "experiments": ("experiments", "roles"),
    "guidance": ("output", "sources", "roles", "logs"),
    "inference": ("inference", "roles"),
    "ingestion": ("api", "state"),
    "output": ("output", "roles"),
    "persistence": ("state", "sources", "output", "logs"),
    "scenario": ("scenarios", "api"),
    "sop": ("sources", "output"),
    "state": ("state", "output"),
    "tools": ("sources", "roles"),
    "tracing": ("logs", "roles"),
}
FILES_THAT_NEED_ALL_CHECKS = {
    ".editorconfig",
    ".env.example",
    ".gitattributes",
    ".gitignore",
    "Makefile",
    "compose.yaml",
    f"{API}pyproject.toml",
}
MARKDOWN = {".md", ".markdown", ".mdx"}

type ChangedPath = tuple[str, str]
type Reasons = dict[str, str]


class Plan(TypedDict):
    jobs: Reasons
    backend_tests: list[str]
    database_tests: list[str]
    check_commands: bool


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def paths_from_diff(diff: bytes) -> list[ChangedPath]:
    fields = iter(os.fsdecode(diff).removesuffix("\0").split("\0") if diff else [])
    changes: list[ChangedPath] = []
    for status in fields:
        kind = status[:1]
        path = next(fields)
        if kind in {"R", "C"}:
            changes.extend((("D" if kind == "R" else "M", path), ("A", next(fields))))
        elif kind in {"A", "D", "M", "T"}:
            changes.append((kind, path))
        else:
            raise ValueError(f"Unsupported git status {status!r}")
    return changes


def read_changed_paths(base: str, head: str) -> list[ChangedPath]:
    if not base or not head:
        raise ValueError("Pass both commit IDs for the pull request.")
    start, end = (
        git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
        for ref in (base, head)
    )
    return paths_from_diff(git("diff", "--name-status", "-z", "--find-renames", start, end, "--"))


def is_test_file(path: PurePosixPath) -> bool:
    return path.name.startswith("test_") and path.suffix == ".py"


def prefer_full_test_files(tests: set[str]) -> list[str]:
    return sorted(
        target for target in tests if "::" not in target or target.split("::", 1)[0] not in tests
    )


def select_checks(changes: list[ChangedPath], *, diff_note: str = "") -> Plan:
    groups: Reasons = {}
    selected: Reasons = {}
    backend_tests: set[str] = set()
    database_tests: set[str] = set()
    migrations = False
    deleted_tests: set[str] = set()
    for status, path in changes:
        file = PurePosixPath(path)
        reason = f"Changed {path!r}"
        if path.startswith((".github/", "tests/support/")) or path in FILES_THAT_NEED_ALL_CHECKS:
            diff_note = diff_note or reason
        elif path.startswith(("docs/", ".claude/")) or file.suffix.lower() in MARKDOWN:
            continue
        elif path.startswith("apps/web/"):
            selected.setdefault("frontend", reason)
        elif path.startswith(f"{API}alembic/") or path == f"{API}alembic.ini":
            migrations = True
            groups.setdefault("state", reason)
        elif path.startswith(SIMULATION_TEST_DIR) and is_test_file(file):
            if status != "D":
                backend_tests.add(path)
            else:
                deleted_tests.add(path)
                groups.setdefault("buildings", reason)
        elif path.startswith("simulation/"):
            groups.setdefault("buildings", reason)
        elif path.startswith(DATABASE_TEST_DIR) and is_test_file(file):
            if status != "D":
                database_tests.add(path)
            else:
                groups.setdefault("state", reason)
        elif path.startswith(API_TESTS) and not is_test_file(file):
            diff_note = diff_note or reason
        elif path.startswith((SOURCE, API_TESTS)):
            relative = path.removeprefix(SOURCE).removeprefix(API_TESTS)
            area = relative.split("/", 1)[0]
            if path.startswith(API_TESTS) and is_test_file(file) and status != "D":
                (database_tests if path in API_DATABASE_TESTS else backend_tests).add(path)
            if area in CHECK_GROUPS_BY_AREA:
                for group in CHECK_GROUPS_BY_AREA[area]:
                    groups.setdefault(group, reason)
            elif relative in {"main.py", "test_run_logs.py"}:
                groups.setdefault("api" if relative == "main.py" else "logs", reason)
            else:
                diff_note = diff_note or reason
        elif path.startswith(("digital_twin/", "sops/")):
            groups.setdefault("sources", reason)
        elif path.startswith(("experiments/", "run_data/", "evaluation/", "scenarios/")):
            groups.setdefault("experiments", reason)
        else:
            diff_note = diff_note or reason

    if diff_note:
        for group in BACKEND_TESTS:
            groups.setdefault(group, diff_note)
        for job in JOBS:
            selected.setdefault(job, diff_note)
    for group, reason in groups.items():
        backend_tests.update(API_TESTS + path for path in BACKEND_TESTS[group])
        if group == "buildings":
            backend_tests.update(BUILDING_TESTS - deleted_tests)
        if group in DATABASE_TESTS_BY_AREA:
            database_tests.update(DATABASE_TEST_DIR + path for path in DATABASE_TESTS_BY_AREA[group])
            selected.setdefault("database", reason)
    if migrations:
        # Run every database test after a migration changes the database.
        database_tests = {path for path in database_tests if not path.startswith(DATABASE_TEST_DIR)}
        database_tests.add(DATABASE_TEST_DIR)
    if "state" in groups:
        database_tests.update(API_DATABASE_TESTS)
    if backend_tests:
        selected.setdefault("backend", next(iter(groups.values()), "Changed an API test"))
    if database_tests:
        selected.setdefault("database", "Changed a database test")
    return {
        "jobs": {job: selected.get(job, "") for job in JOBS},
        "backend_tests": prefer_full_test_files(backend_tests),
        "database_tests": prefer_full_test_files(database_tests),
        "check_commands": "experiments" in groups,
    }


def check_results(plan: Plan, results: dict[str, str]) -> list[str]:
    if set(plan["jobs"]) != set(JOBS) or results.get("plan") != "success":
        return ["The check plan is missing or failed."]
    errors = []
    for job, reason in plan["jobs"].items():
        expected = "success" if reason else "skipped"
        actual = results.get(job, "missing")
        print(f"{job}: {actual}. {reason or 'This job does not cover the changed files.'}")
        if actual != expected:
            errors.append(f"{job}: expected {expected}, got {actual}.")
    return errors


def run_tests(part: str, plan: Plan) -> int:
    tests = plan["backend_tests"] if part == "backend" else plan["database_tests"]
    if not tests:
        raise ValueError(f"No tests selected for {part}.")
    print(f"Checking {len(tests)} test paths.", flush=True)
    return subprocess.call(
        [sys.executable, "-m", "pytest", "-c", f"{API}pyproject.toml", "-q", *tests],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "result", "backend", "database"))
    args = parser.parse_args()
    if args.command == "plan":
        try:
            plan = select_checks(read_changed_paths(os.environ["BASE_SHA"], os.environ["HEAD_SHA"]))
        except (KeyError, ValueError, StopIteration, subprocess.CalledProcessError):
            plan = select_checks([], diff_note="Run all focused checks because the changed files could not be read.")
        print(json.dumps(plan, indent=2))
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
            for job, reason in plan["jobs"].items():
                print(f"{job}={'true' if reason else 'false'}", file=output)
            print(f"commands={'true' if plan['check_commands'] else 'false'}", file=output)
            print(f"checks={json.dumps(plan)}", file=output)
        return 0
    if args.command == "result":
        needs = json.loads(os.environ["CHECK_RESULTS"])
        if needs.get("plan", {}).get("result") != "success" or not os.environ["CHECK_PLAN"]:
            print("The check plan is missing or failed.", file=sys.stderr)
            return 1
        plan = json.loads(os.environ["CHECK_PLAN"])
        errors = check_results(plan, {job: data["result"] for job, data in needs.items()})
        for error in errors:
            print(error, file=sys.stderr)
        return int(bool(errors))
    return run_tests(args.command, json.loads(os.environ["CHECK_PLAN"]))


if __name__ == "__main__":
    raise SystemExit(main())
