"""Offline one-shot admission/packaging tests; never dispatch Actions or inference."""

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from incident_platform.experiments import actions_smoke as ops

SHA = "a" * 40


def fixture():
    body = json.dumps(ops.admission_record(SHA), sort_keys=True)
    prefix = f"/repos/{ops.REPOSITORY}"
    current = {"id": 200, "head_sha": SHA, "run_attempt": 1,
               "event": "workflow_dispatch", "workflow_id": 3}
    responses = {
        f"{prefix}/actions/runs/200": current,
        f"{prefix}/actions/workflows/3": {"path": ops.WORKFLOW, "state": "active"},
        f"{prefix}/actions/workflows/3/runs?event=workflow_dispatch&per_page=100&page=1": {
            "total_count": 1, "workflow_runs": [current]},
        f"{prefix}/issues/comments/7": {"id": 7, "user": {"login": "lehoangluan1"},
            "issue_url": f"https://api.github.com{prefix}/issues/15",
            "created_at": "2026-10-25T00:00:00Z", "updated_at": "2026-10-25T00:00:00Z",
            "body": body},
    }
    arguments = {"repository": ops.REPOSITORY, "sha": SHA, "expected_sha": SHA,
                     "run_id": 200, "run_attempt": 1, "comment_id": 7,
                     "comment_sha256": hashlib.sha256(body.encode()).hexdigest(), "get": responses.__getitem__}
    return arguments, responses


def test_only_exact_first_dispatch_and_coordinator_receipt_admit():
    args, _ = fixture()
    result = ops.verify_admission(**args)
    assert result["history_run_ids"] == [200]
    assert result["admission"]["max_model_calls"] == 12


@pytest.mark.parametrize("fault", ["rerun", "code", "repository", "comment_digest", "author", "edited",
    "bounds", "numeric_bool", "workflow", "current", "earlier", "missing", "duplicate", "capped", "api"])
def test_admission_fail_closed(fault):
    args, responses = fixture()
    comment = responses[f"/repos/{ops.REPOSITORY}/issues/comments/7"]
    history = responses[next(k for k in responses if "?event=" in k)]
    if fault == "rerun":
        args["run_attempt"] = 2
    elif fault == "code":
        args["expected_sha"] = "b" * 40
    elif fault == "repository":
        args["repository"] = "other/repo"
    elif fault == "comment_digest":
        args["comment_sha256"] = "0" * 64
    elif fault == "author":
        comment["user"]["login"] = "someone-else"
    elif fault == "edited":
        comment["updated_at"] = "2026-10-25T01:00:00Z"
    elif fault in ("bounds", "numeric_bool"):
        value = json.loads(comment["body"])
        value["max_model_calls" if fault == "bounds" else "retries"] = 13 if fault == "bounds" else False
        comment["body"] = json.dumps(value)
        args["comment_sha256"] = hashlib.sha256(comment["body"].encode()).hexdigest()
    elif fault == "workflow":
        responses[f"/repos/{ops.REPOSITORY}/actions/workflows/3"]["path"] = ".github/workflows/ci.yml"
    elif fault == "current":
        responses[f"/repos/{ops.REPOSITORY}/actions/runs/200"]["event"] = "push"
    elif fault == "earlier":
        history["workflow_runs"].append({"id": 199, "event": "workflow_dispatch"})
        history["total_count"] = 2
    elif fault == "missing":
        history["total_count"] = 2
    elif fault == "duplicate":
        history["workflow_runs"] *= 2
        history["total_count"] = 2
    elif fault == "capped":
        history["total_count"] = 1000
    else:
        def unavailable(path):
            raise OSError("unavailable")
        args["get"] = unavailable
    with pytest.raises((ValueError, OSError)):
        ops.verify_admission(**args)


def test_paginated_history_complete_and_race_rejected():
    args, responses = fixture()
    key = next(k for k in responses if "?event=" in k)
    responses[key] = {"total_count": 101, "workflow_runs": [
        {"id": i, "event": "workflow_dispatch"} for i in range(200, 300)]}
    responses[key[:-1] + "2"] = {"total_count": 101, "workflow_runs": [
        {"id": 300, "event": "workflow_dispatch"}]}
    assert len(ops.verify_admission(**args)["history_run_ids"]) == 101
    responses[key[:-1] + "2"]["total_count"] = 102
    with pytest.raises(ValueError, match="changed"):
        ops.verify_admission(**args)


def test_package_preserves_original_hidden_failure_bytes_and_inventory(tmp_path):
    root = tmp_path / "originals"
    root.mkdir()
    (root / ".receipt").write_bytes(b"exact receipt")
    (root / "failure.json").write_bytes(b'{"status":"unresolved"}\n')
    archive = tmp_path / "packet.tar.gz"
    ops.package(root, archive)
    with tarfile.open(archive) as packet:
        for item in json.loads((root / "inventory.json").read_text())["files"]:
            member = packet.extractfile("evidence/" + item["path"])
            assert member is not None
            raw = member.read()
            assert raw == (root / item["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            assert len(raw) == item["bytes"]
    with pytest.raises(ValueError):
        ops.package(root, archive)


def test_package_rejects_external_symlink_and_nested_output(tmp_path):
    root = tmp_path / "originals"
    root.mkdir()
    with pytest.raises(ValueError, match="outside"):
        ops.package(root, root / "packet.tar.gz")
    try:
        (root / "link").symlink_to(tmp_path / "outside")
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows account lacks the privilege required to construct a symlink")
    with pytest.raises(ValueError, match="symlinks"):
        ops.package(root, tmp_path / "packet.tar.gz")


def test_workflow_is_only_manual_read_only_and_uses_existing_runner():
    root = Path(__file__).resolve().parents[3]
    workflow = (root / ops.WORKFLOW).read_text()
    assert "workflow_dispatch:" in workflow
    assert all(trigger not in workflow for trigger in ("  push:", "  pull_request:", "  schedule:"))
    assert ": write" not in workflow
    assert "cancel-in-progress: false" in workflow
    assert "python-version: '3.12.14'" in workflow
    assert "local_common_cli execute" in workflow and "local_common_cli inspect" in workflow
    assert workflow.index("Retain preregistration") < workflow.index("local_common_cli execute")
    assert "--no-owner --no-acl" in workflow
    assert "overwrite: false" in workflow


@pytest.mark.parametrize("fault", ["sha", "digest", "identity", "object", "workflow_id", "empty_history",
    "event", "count", "comment_id", "comment_issue", "comment_time", "comment_body", "page_type"])
def test_malformed_remote_values_never_grant_admission(fault):
    args, responses = fixture()
    prefix = f"/repos/{ops.REPOSITORY}"
    current = responses[prefix + "/actions/runs/200"]
    history = responses[next(k for k in responses if "?event=" in k)]
    comment = responses[prefix + "/issues/comments/7"]
    if fault == "sha":
        args["sha"] = args["expected_sha"] = "main"
    elif fault == "digest":
        args["comment_sha256"] = "missing"
    elif fault == "identity":
        args["comment_id"] = 0
    elif fault == "object":
        responses[prefix + "/actions/runs/200"] = []
    elif fault == "workflow_id":
        current["workflow_id"] = True
    elif fault == "empty_history":
        history["workflow_runs"] = []
    elif fault == "event":
        history["workflow_runs"] = [{"id": 200, "event": "push"}]
    elif fault == "count":
        history["total_count"] = False
    elif fault == "comment_id":
        comment["id"] = 8
    elif fault == "comment_issue":
        comment["issue_url"] = "https://example.invalid/15"
    elif fault == "comment_time":
        comment["created_at"] = None
    elif fault == "comment_body":
        comment["body"] = 1
    else:
        history["workflow_runs"] = {}
    with pytest.raises(ValueError):
        ops.verify_admission(**args)


def test_snapshot_provisioning_copies_only_pinned_files_and_verifies(monkeypatch, tmp_path):
    from types import SimpleNamespace

    original = tmp_path / "cached"
    original.write_bytes(b"original model fixture, never loaded")
    expected = {"model.safetensors": hashlib.sha256(original.read_bytes()).hexdigest()}
    monkeypatch.setattr(ops._local_tool_worker, "MODEL_FILES", expected)
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        return original
    monkeypatch.setattr(ops.importlib, "import_module", lambda name: SimpleNamespace(hf_hub_download=download))
    destination = tmp_path / "snapshot"
    ops.acquire_snapshot(destination)
    assert (destination / "model.safetensors").read_bytes() == original.read_bytes()
    assert calls == [{"repo_id": "Qwen/Qwen2.5-1.5B-Instruct", "revision":
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "filename": "model.safetensors", "token": False}]
    with pytest.raises(FileExistsError):
        ops.acquire_snapshot(destination)


def test_api_reads_are_fixed_scope_bounded_and_authenticated(monkeypatch):
    from io import BytesIO

    calls = []
    monkeypatch.setenv("GH_TOKEN", "test-only-not-retained")
    def response(request, *, timeout):
        calls.append((request.full_url, request.headers, timeout))
        return BytesIO(b'{"ok":true}')
    monkeypatch.setattr(ops.urllib.request, "urlopen", response)
    assert ops.github_get(f"/repos/{ops.REPOSITORY}/actions/runs/200") == {"ok": True}
    assert calls[0][0].startswith("https://api.github.com/") and calls[0][2] == 30
    with pytest.raises(ValueError, match="scope"):
        ops.github_get("https://other.invalid/secret")
    monkeypatch.setattr(ops.urllib.request, "urlopen", lambda *a, **kw: BytesIO(b"x" * 8_000_001))
    with pytest.raises(ValueError, match="bound"):
        ops.github_get(f"/repos/{ops.REPOSITORY}/actions/runs/200")


def test_cli_admission_and_package_error_redact_dependency_messages(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sys.argv", ["actions_smoke", "admit", "--directory", str(tmp_path / "evidence")])
    args, _ = fixture()
    for name, value in {"GITHUB_REPOSITORY": args["repository"], "GITHUB_SHA": SHA,
        "EXPECTED_CODE_SHA": SHA, "GITHUB_RUN_ID": "200", "GITHUB_RUN_ATTEMPT": "1",
        "ADMISSION_COMMENT_ID": "7", "ADMISSION_COMMENT_SHA256": args["comment_sha256"]}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ops, "github_get", args["get"])
    ops.main()
    assert (tmp_path / "evidence/admission.json").is_file()
    monkeypatch.setattr("sys.argv", ["actions_smoke", "package", "--directory", str(tmp_path)])
    with pytest.raises(SystemExit):
        ops.main()
    assert json.loads(capsys.readouterr().out) == {"status": "failed", "exception_kind": "ValueError"}


def test_runtime_preflight_fails_before_installation_record_on_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["actions_smoke", "runtime", "--directory", str(tmp_path)])
    monkeypatch.setattr(ops.platform, "python_version", lambda: "3.12.15")
    with pytest.raises(SystemExit):
        ops.main()
    assert not (tmp_path / "installed-packages.json").exists()


def test_packaging_rejects_missing_source_and_preserves_existing_inventory(tmp_path):
    with pytest.raises(ValueError):
        ops.package(tmp_path / "missing", tmp_path / "packet")
    (tmp_path / "inventory.json").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        ops.package(tmp_path, tmp_path.parent / "other-packet.tar.gz")
    assert (tmp_path / "inventory.json").read_bytes() == b"original"


def test_package_bounds_fail_without_truncating_originals(monkeypatch, tmp_path):
    root = tmp_path / "originals"
    root.mkdir()
    original = root / "large"
    original.write_bytes(b"ninebytes")
    monkeypatch.setattr(ops, "MAX_PACKAGE_BYTES", 8)
    with pytest.raises(ValueError, match="bound"):
        ops.package(root, tmp_path / "packet")
    assert original.read_bytes() == b"ninebytes"
    assert not (root / "inventory.json").exists()


def test_cli_provisioning_runtime_and_package_are_separate_commands(monkeypatch, tmp_path):
    from types import SimpleNamespace

    root = tmp_path / "evidence"
    root.mkdir()
    nested = root / "nested"
    nested.mkdir()
    (nested / "original").write_bytes(b"source")
    monkeypatch.setattr(ops.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(ops.importlib.metadata, "version", ops._local_tool_worker.RUNTIME.__getitem__)
    monkeypatch.setattr(ops.importlib.metadata, "distributions", lambda: [
        SimpleNamespace(metadata={"Name": "example"}, version="1.0")])
    monkeypatch.setattr("sys.argv", ["actions_smoke", "runtime", "--directory", str(root)])
    ops.main()
    assert json.loads((root / "installed-packages.json").read_text()) == [{"name": "example", "version": "1.0"}]
    called = []
    monkeypatch.setattr(ops, "acquire_snapshot", called.append)
    monkeypatch.setattr("sys.argv", ["actions_smoke", "snapshot", "--directory", str(tmp_path / "model")])
    ops.main()
    assert called == [tmp_path / "model"]
    monkeypatch.setattr("sys.argv", ["actions_smoke", "package", "--directory", str(root),
                                     "--target", str(tmp_path / "packet.tar.gz")])
    ops.main()
    assert (tmp_path / "packet.tar.gz").is_file()


def test_job_environment_uses_only_available_github_contexts():
    workflow = (Path(__file__).resolve().parents[3] / ops.WORKFLOW).read_text()
    job_environment = workflow.split("    env:\n", 1)[1].split("    steps:\n", 1)[0]
    assert "runner." not in job_environment
    assert "job." not in job_environment
    assert "Initialize controlled runner-local paths" in workflow
    assert '"$RUNNER_TEMP" >> "$GITHUB_ENV"' in workflow
    assert workflow.index("Initialize controlled runner-local paths") < workflow.index("Read-only one-shot admission")


@pytest.mark.parametrize("memory,disk,allowed", [(6, 8, True), (5, 8, False), (6, 7, False), (7, 9, True)])
def test_measured_resource_floors_are_not_peak_or_cost_claims(memory, disk, allowed):
    record = ops.resource_record(f"MemAvailable: {memory * 1024 * 1024} kB\n", disk * 1024 ** 3)
    assert record["admitted"] is allowed
    assert record["mem_available_bytes"] == memory * 1024 ** 3
    assert record["compute_cost"] is None
    assert "not a measured peak-fit" in record["scope"]


@pytest.mark.parametrize("meminfo,disk", [("", 1), ("MemAvailable: 4 MB", 1),
    ("MemAvailable: -1 kB", 1), ("MemAvailable: 1 kB\nMemAvailable: 1 kB", 1),
    ("MemAvailable: 1 kB", False), ("MemAvailable: 1 kB", -1)])
def test_unknown_resource_measurements_fail_closed(meminfo, disk):
    with pytest.raises(ValueError, match="actual available"):
        ops.resource_record(meminfo, disk)


def test_failed_resource_admission_retains_actual_measurements(monkeypatch, tmp_path):
    from pathlib import PurePosixPath, PureWindowsPath
    from types import SimpleNamespace

    original = Path.read_text

    def read_text(path, *args, **kwargs):
        # Windows renders native separators; match the same proc selector on either host.
        if path.as_posix() == "/proc/meminfo":
            return "MemAvailable: 1 kB"
        return original(path, *args, **kwargs)

    assert read_text(PurePosixPath("/proc/meminfo")) == "MemAvailable: 1 kB"
    assert read_text(PureWindowsPath("/proc/meminfo")) == "MemAvailable: 1 kB"
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(ops.shutil, "disk_usage", lambda _: SimpleNamespace(free=ops.MIN_FREE_DISK))
    monkeypatch.setattr("sys.argv", ["actions_smoke", "resources", "--directory", str(tmp_path)])
    with pytest.raises(SystemExit):
        ops.main()
    record = json.loads((tmp_path / "resource-admission.json").read_text())
    assert record["mem_available_bytes"] == 1024 and record["admitted"] is False
