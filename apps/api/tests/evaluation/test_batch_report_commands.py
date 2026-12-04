"""The report command reads the original archive."""

import asyncio
import json
import runpy
import sys
from pathlib import Path

import pytest
from comparison_cases import matrix
from test_raw_evidence_runs import CATALOG, ORIGIN, REPO_SCENARIOS

from incident_platform.contracts.baselines import B1, B2, B3
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.evaluation import benchmark_accounting_cli
from incident_platform.evaluation.benchmark_accounting_cli import audit_archive, main
from incident_platform.experiments.inputs.benchmark_plan import (
    BenchmarkPlan,
    UnfinishedBenchmarkAttempt,
)
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import _unknown_usage
from incident_platform.experiments.storage.benchmark_archive import write_benchmark
from incident_platform.experiments.storage.run_records import SAVED_RUN_STRUCTURE
from incident_platform.inference import FakeInferenceAdapter
from incident_platform.inference.port import InferencePort
from incident_platform.persistence.state_store import PostgresStore


@pytest.fixture
def packet(tmp_path):
    plan, source = matrix()
    reservation = ReservedAttempt(
        run_id="reserved-b3", trace_id="reserved-b3-trace", config_id=plan.configs[-1].config_id,
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    unfinished_attempt = UnfinishedBenchmarkAttempt(
        reservation=reservation, execution=None, action_trace=None, ingestion_trace=None,
        recovery=None, inputs={}, finish_attempts=(),
    )
    archive = tmp_path / "archive"
    asyncio.run(write_benchmark(
        archive, plan=plan, attempts=(), source=lambda _: source,
        export_id="saved-run-accounting", created_at="2026-01-01T00:00:00.000000Z", in_flight=unfinished_attempt,
    ))
    path = tmp_path / "expected-plan.json"
    path.write_text(plan.model_dump_json())
    return archive, path, plan, reservation


def arguments(archive: Path, plan: Path) -> list[str]:
    return ["benchmark-accounting", "--directory", str(archive), "--plan", str(plan),
            "--scenarios", str(REPO_SCENARIOS), "--replay-origin", ORIGIN.isoformat()]


def test_cli_reports_unfinished_runs_and_missing_usage(packet, monkeypatch, capsys):
    archive, path, _plan, reservation = packet

    def forbidden(*args, **kwargs):
        raise AssertionError("reading the archive must not start a run")

    monkeypatch.setattr(PostgresStore, "from_url", forbidden)
    monkeypatch.setattr(FakeInferenceAdapter, "generate", forbidden)
    monkeypatch.setattr(InferencePort, "invoke", forbidden)
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    before = {file.relative_to(archive): file.read_bytes() for file in archive.rglob("*") if file.is_file()}
    runpy.run_path(benchmark_accounting_cli.__file__, run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["inspection"] == SAVED_RUN_STRUCTURE
    assert report["planned_cells"] == 3
    assert report["cell_status_counts"] == {"missing_or_unexecuted": 2, "result_unconfirmed": 1}
    assert [cell["configuration"] for cell in report["cells"]] == [B1, B2, B3]
    assert report["cells"][-1]["reservation"] == reservation.model_dump(mode="json")
    assert all(cell["resolved_run_id"] is None and cell["attempts"] == [] for cell in report["cells"])
    original_manifest = json.loads((archive / "manifest.json").read_bytes())
    assert report["manifest_total_attempt_usage"] == original_manifest["total_attempt_usage"]
    assert report["manifest_total_attempt_usage"]["llm_calls"]["value"] is None
    assert report["manifest_total_attempt_usage"]["llm_calls"]["reason"]
    assert before == {file.relative_to(archive): file.read_bytes() for file in archive.rglob("*") if file.is_file()}


@pytest.mark.parametrize("fault", ["origin", "plan", "source"])
async def test_independent_plan_source_and_origin_are_required(packet, fault):
    archive, _path, plan, _reservation = packet
    origin = ORIGIN
    if fault == "origin":
        origin = origin.replace(year=2025)
    elif fault == "plan":
        plan = BenchmarkPlan(policy_version=plan.policy_version, configs=tuple(reversed(plan.configs)))
    else:
        source = archive / "sources" / f"{plan.configs[0].config_id}.json"
        source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises((ValueError, ArtifactRejectedError)):
        await audit_archive(archive, expected_plan=plan, catalog=CATALOG, replay_origin=origin)


@pytest.mark.parametrize("fault", ["manifest_version", "config_version", "duplicate_plan_key", "missing_file"])
def test_cli_rejects_unsupported_or_invalid_input_without_echo(packet, monkeypatch, capsys, fault):
    archive, path, _plan, _reservation = packet
    if fault == "manifest_version":
        target = archive / "manifest.json"
        document = json.loads(target.read_bytes())
        document["schema_version"] = "unexpected_format"
        target.write_text(json.dumps(document))
    elif fault == "config_version":
        document = json.loads(path.read_bytes())
        document["configs"][0]["schema_version"] = "unexpected_format"
        path.write_text(json.dumps(document))
    elif fault == "duplicate_plan_key":
        path.write_text('{"policy_version":"private-test-data","policy_version":"duplicate"}')
    else:
        path = path.parent / "sensitive-fixture-missing"
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    output = capsys.readouterr().out
    assert json.loads(output)["status"] == "rejected"
    assert "private-test-data" not in output


@pytest.mark.parametrize("document", [[], None, "private-test-data"])
def test_cli_rejects_nonobject_manifest_without_traceback(packet, monkeypatch, capsys, document):
    archive, path, _plan, _reservation = packet
    (archive / "manifest.json").write_text(json.dumps(document))
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == {"status": "rejected", "exception_kind": "TypeError"}
    assert not output.err


@pytest.mark.parametrize("change", [
    "extra_file", "changed_bytes", "same_name_in_other_case", "indexed_extra_file",
    "score_reference", "wrong_settings_file", "different_settings",
])
async def test_saved_archive_checks_its_files_and_the_expected_plan(
    packet: tuple[Path, Path, BenchmarkPlan, ReservedAttempt], change: str
) -> None:
    from hashlib import sha256

    archive, _path, plan, _reservation = packet
    manifest_path = archive / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    settings = manifest["config_refs"][0]

    def write_file(path: str, data: bytes) -> None:
        target = archive / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        checksum = sha256(data).hexdigest()
        for item in manifest["artifact_index"]:
            if item["path"] == path:
                item["sha256"] = checksum
                break
        else:
            manifest["artifact_index"].append({"path": path, "sha256": checksum})

    if change == "extra_file":
        (archive / "extra.txt").write_text("Extra content")
    elif change == "changed_bytes":
        (archive / settings).write_text("Changed content")
    elif change == "same_name_in_other_case":
        write_file(settings.upper(), (archive / settings).read_bytes())
    elif change == "indexed_extra_file":
        write_file("extra.txt", b"Extra content")
    elif change == "score_reference":
        manifest["result_refs"] = [settings]
    elif change == "wrong_settings_file":
        manifest["config_refs"] = [f"sources/{plan.configs[0].config_id}.json"]
    else:
        document = json.loads((archive / settings).read_bytes())
        document["config_id"] = "different_case_settings"
        write_file(settings, json.dumps(document).encode())

    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, ArtifactRejectedError)):
        await audit_archive(archive, expected_plan=plan, catalog=CATALOG, replay_origin=ORIGIN)
