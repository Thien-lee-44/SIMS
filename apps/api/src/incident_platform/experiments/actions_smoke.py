"""One-shot Actions admission and inspection packaging, never an inference runner."""

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference import _local_tool_worker

REPOSITORY = "lehoangluan1/smart-incident-management-system"
WORKFLOW = ".github/workflows/native-tool-experiment.yml"
CAMPAIGN = "local-common-tools-actions-r1"
ADMISSION_ISSUE = 15
MAX_PACKAGE_BYTES = 1024 ** 3
MAX_PAGES = 10  # A capped/large history is inconclusive, never a fresh allowance.


def document(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError("expected JSON object")
    return value


def admission_record(code_sha: str) -> dict[str, object]:
    if re.fullmatch(r"[0-9a-f]{40}", code_sha) is None:
        raise ValueError("exact commit required")
    return {"schema": "one-shot-engineering-admission-r1", "campaign": CAMPAIGN,
            "code_sha": code_sha, "authorization": "execute_once_engineering_only",
            "original_attempts": 4, "max_model_calls": 12, "max_input_tokens": 24576,
            "max_output_tokens": 1536, "model_timeout_seconds": 120,
            "dispatch_window_seconds": 1800, "retries": 0, "paid_provider_calls": 0}


def verify_admission(*, repository: str, sha: str, expected_sha: str, run_id: int,
                     run_attempt: int, comment_id: int, comment_sha256: str,
                     get: Callable[[str], object]) -> dict[str, object]:
    if repository != REPOSITORY or sha != expected_sha or run_attempt != 1:
        raise ValueError("repository, code or first-run gate differs")
    expected = admission_record(sha)
    if re.fullmatch(r"[0-9a-f]{64}", comment_sha256) is None:
        raise ValueError("exact coordinator admission digest required")
    if type(run_id) is not int or type(comment_id) is not int or run_id < 1 or comment_id < 1:
        raise ValueError("actual run and admission identities required")
    prefix = f"/repos/{REPOSITORY}"
    current = document(get(f"{prefix}/actions/runs/{run_id}"))
    workflow_id = current.get("workflow_id")
    if (current.get("id") != run_id or current.get("head_sha") != sha
            or type(current.get("run_attempt")) is not int or current.get("run_attempt") != 1
            or current.get("event") != "workflow_dispatch"
            or type(workflow_id) is not int):
        raise ValueError("current run is not the exact manual execution")
    workflow = document(get(f"{prefix}/actions/workflows/{workflow_id}"))
    if workflow.get("path") != WORKFLOW or workflow.get("state") != "active":
        raise ValueError("unexpected workflow identity")
    seen: set[int] = set()
    total: int | None = None
    for page in range(1, MAX_PAGES + 1):
        response = document(get(f"{prefix}/actions/workflows/{workflow_id}/runs?event=workflow_dispatch&per_page=100&page={page}"))
        count = response.get("total_count")
        runs = response.get("workflow_runs")
        if type(count) is not int or not 1 <= count < MAX_PAGES * 100 or not isinstance(runs, list):
            raise ValueError("dispatch history is unavailable or capped")
        if total is not None and total != count:
            raise ValueError("dispatch history changed during admission")
        total = count
        for value in runs:
            run = document(value)
            identity = run.get("id")
            if type(identity) is not int or identity in seen or run.get("event") != "workflow_dispatch":
                raise ValueError("dispatch history is incomplete or inconsistent")
            seen.add(identity)
            if identity < run_id:
                raise ValueError("campaign already dispatched; reconcile, never reset")
        if len(runs) < 100:
            break
    if total != len(seen) or run_id not in seen:
        raise ValueError("complete current dispatch history is required")
    comment = document(get(f"{prefix}/issues/comments/{comment_id}"))
    author = document(comment.get("user"))
    if (type(comment.get("id")) is not int or comment.get("id") != comment_id
            or author.get("login") != "lehoangluan1"
            or comment.get("issue_url") != f"https://api.github.com{prefix}/issues/{ADMISSION_ISSUE}"
            or not isinstance(comment.get("created_at"), str)
            or comment.get("created_at") != comment.get("updated_at")
            or not isinstance(comment.get("body"), str)):
        raise ValueError("original coordinator admission record required")
    body = comment["body"]
    assert isinstance(body, str)
    if hashlib.sha256(body.encode()).hexdigest() != comment_sha256:
        raise ValueError("admission bytes changed")
    actual = document(strict_json_loads(body))
    # JSON typed comparison avoids booleans posing as numeric limits.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("admission record differs from exact code/campaign/limits")
    return {"admission": actual, "comment_id": comment_id,
            "comment_body_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "run_id": run_id, "run_attempt": run_attempt, "repository": repository,
            "workflow_id": workflow_id, "history_run_ids": sorted(seen),
            "scope": "one-shot engineering; no model-quality or portable-resume authority"}


def github_get(path: str) -> object:
    if not path.startswith(f"/repos/{REPOSITORY}/"):
        raise ValueError("unexpected API scope")
    request = urllib.request.Request("https://api.github.com" + path, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
    })
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(8_000_001)
    if len(raw) > 8_000_000:
        raise ValueError("API response exceeds admission bound")
    return strict_json_loads(raw)


def write_new(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def package(directory: Path, target: Path) -> None:
    if directory.is_symlink() or not directory.is_dir() or target.exists():
        raise ValueError("fresh package and real evidence directory required")
    root = directory.resolve()
    if target.resolve().is_relative_to(root):
        raise ValueError("package must be outside evidence")
    files = []
    snapshots: dict[str, bytes] = {}
    size = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("evidence symlinks/special files are not exportable")
        if path.is_file():
            if path.stat().st_size > MAX_PACKAGE_BYTES - size:
                raise ValueError("evidence exceeds packaging bound; originals unchanged")
            with path.open("rb") as stream:
                raw = stream.read(MAX_PACKAGE_BYTES - size + 1)
            size += len(raw)
            if size > MAX_PACKAGE_BYTES:
                raise ValueError("evidence exceeds packaging bound; originals unchanged")
            snapshots[str(path.relative_to(root))] = raw
            files.append({"path": str(path.relative_to(root)), "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest()})
    write_new(root / "inventory.json", {"files": files,
        "scope": "inspection only; originals and synthetic DB snapshot are not portable resume authority"})
    snapshots["inventory.json"] = (root / "inventory.json").read_bytes()
    with tarfile.open(target, "x:gz") as archive:
        for name, raw in snapshots.items():
            entry = tarfile.TarInfo("evidence/" + name)
            entry.size, entry.mode = len(raw), 0o600
            archive.addfile(entry, io.BytesIO(raw))



MIN_AVAILABLE_RAM = 6 * 1024 ** 3
MIN_FREE_DISK = 8 * 1024 ** 3


def resource_record(meminfo: str, free_disk_bytes: int) -> dict[str, object]:
    available = [line.split() for line in meminfo.splitlines() if line.startswith("MemAvailable:")]
    if (len(available) != 1 or len(available[0]) != 3 or available[0][2] != "kB"
            or not available[0][1].isdigit() or type(free_disk_bytes) is not int or free_disk_bytes < 0):
        raise ValueError("actual available RAM and disk measurements required")
    memory = int(available[0][1]) * 1024
    return {"mem_available_bytes": memory, "disk_free_bytes": free_disk_bytes,
            "minimum_available_ram_bytes": MIN_AVAILABLE_RAM, "minimum_free_disk_bytes": MIN_FREE_DISK,
            "admitted": memory >= MIN_AVAILABLE_RAM and free_disk_bytes >= MIN_FREE_DISK,
            "scope": "necessary engineering guardrails; not a measured peak-fit or free-quota guarantee",
            "compute_cost": None}


def check_resources(directory: Path) -> None:
    value = resource_record(Path("/proc/meminfo").read_text(), shutil.disk_usage(directory).free)
    write_new(directory / "resource-admission.json", value)
    if not value["admitted"]:
        raise ValueError("runner below conservative resource floors; no automatic fallback")


def acquire_snapshot(destination: Path) -> None:
    # Provisioning only; execution worker remains strictly offline. No model load.
    sdk = importlib.import_module("huggingface_hub")

    destination.mkdir(parents=True, exist_ok=False)
    for name in _local_tool_worker.MODEL_FILES:
        cached = sdk.hf_hub_download(repo_id="Qwen/Qwen2.5-1.5B-Instruct",
            revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306", filename=name, token=False)
        shutil.copyfile(cached, destination / name)
    _local_tool_worker.check_snapshot(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("admit", "snapshot", "package", "runtime", "resources"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "admit":
            record = verify_admission(repository=os.environ["GITHUB_REPOSITORY"],
                sha=os.environ["GITHUB_SHA"], expected_sha=os.environ["EXPECTED_CODE_SHA"],
                run_id=int(os.environ["GITHUB_RUN_ID"]), run_attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]),
                comment_id=int(os.environ["ADMISSION_COMMENT_ID"]),
                comment_sha256=os.environ["ADMISSION_COMMENT_SHA256"], get=github_get)
            args.directory.mkdir(parents=True, exist_ok=False)
            write_new(args.directory / "admission.json", record)
        elif args.command == "resources":
            check_resources(args.directory)
        elif args.command == "snapshot":
            acquire_snapshot(args.directory)
        elif args.command == "runtime":
            if platform.python_version() != "3.12.14" or {
                name: importlib.metadata.version(name) for name in _local_tool_worker.RUNTIME
            } != _local_tool_worker.RUNTIME:
                raise ValueError("exact optional runtime required before model acquisition")
            write_new(args.directory / "installed-packages.json", sorted(
                ({"name": d.metadata["Name"], "version": d.version} for d in importlib.metadata.distributions()),
                key=lambda d: d["name"]))
        else:
            if args.target is None:
                raise ValueError("package target required")
            package(args.directory, args.target)
    except Exception as exc:  # noqa: BLE001 - Never print API/DB credentials in dependency errors.
        print(json.dumps({"status": "failed", "exception_kind": type(exc).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
