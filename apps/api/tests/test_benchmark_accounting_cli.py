"""Offline CLI reaches original archive validation, without installing execution owners."""

import asyncio
import json
import runpy
import sys
from pathlib import Path

import pytest
from neutral_matrix_fixtures import matrix
from test_b1_pilot_runner import CATALOG, ORIGIN, REPO_SCENARIOS
from test_benchmark_failures import retry_config
from test_neutral_benchmark import raw_environment

from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.evaluation import benchmark_accounting_cli
from incident_platform.evaluation.benchmark_accounting_cli import audit_archive, main
from incident_platform.experiments.benchmark_archive import write_benchmark
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import (
    FrozenBenchmarkPlan,
    PendingBenchmarkAttempt,
)
from incident_platform.experiments.paired_execution import _unknown_usage
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.port import InferencePort, ProviderError
from incident_platform.persistence.store import PostgresStore


@pytest.fixture
def packet(tmp_path):
    plan, source = matrix()
    reservation = ReservedAttempt(
        run_id="reserved-b3", trace_id="reserved-b3-trace", config_id=plan.configs[-1].config_id,
        retry_of_run_id=None, usage=_unknown_usage(),
    )
    pending = PendingBenchmarkAttempt(
        reservation=reservation, execution=None, action_trace=None, ingestion_trace=None,
        recovery=None, inputs={}, terminal_actions=(),
    )
    archive = tmp_path / "archive"
    asyncio.run(write_benchmark(
        archive, plan=plan, attempts=(), source=lambda _: source,
        export_id="offline-accounting", created_at="2026-01-01T00:00:00.000000Z", in_flight=pending,
    ))
    path = tmp_path / "expected-plan.json"
    path.write_text(plan.model_dump_json())
    return archive, path, plan, reservation


def arguments(archive: Path, plan: Path) -> list[str]:
    return ["benchmark-accounting", "--directory", str(archive), "--plan", str(plan),
            "--scenarios", str(REPO_SCENARIOS), "--replay-origin", ORIGIN.isoformat()]


def test_cli_preserves_pending_missing_unknown_usage_without_runtime(packet, monkeypatch, capsys):
    archive, path, _plan, reservation = packet

    def forbidden(*args, **kwargs):
        raise AssertionError("offline accounting must not install a runtime owner")

    monkeypatch.setattr(PostgresStore, "from_url", forbidden)
    monkeypatch.setattr(OwnedBenchmarkProducer, "__init__", forbidden)
    monkeypatch.setattr(FakeInferenceAdapter, "generate", forbidden)
    monkeypatch.setattr(InferencePort, "invoke", forbidden)
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    before = {file.relative_to(archive): file.read_bytes() for file in archive.rglob("*") if file.is_file()}
    runpy.run_path(benchmark_accounting_cli.__file__, run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["inspection"] == "structural-original-observations-only"
    assert report["planned_cells"] == 3
    assert report["cell_status_counts"] == {"missing_or_unexecuted": 2, "pending": 1}
    assert [cell["configuration"] for cell in report["cells"]] == ["B1", "B2", "B3"]
    assert report["cells"][-1]["reservation"] == reservation.model_dump(mode="json")
    assert all(cell["resolved_run_id"] is None and cell["attempts"] == [] for cell in report["cells"])
    original_manifest = json.loads((archive / "manifest.json").read_bytes())
    assert report["manifest_total_attempt_usage"] == original_manifest["total_attempt_usage"]
    assert report["manifest_total_attempt_usage"]["llm_calls"]["value"] is None
    assert report["manifest_total_attempt_usage"]["llm_calls"]["reason"]
    assert before == {file.relative_to(archive): file.read_bytes() for file in archive.rglob("*") if file.is_file()}


async def test_original_retry_and_observed_usage_survive_cli_projection(tmp_path):
    config = retry_config()
    adapter = FakeInferenceAdapter([
        FakeReply(error=ProviderError(provider_code="synthetic-unavailable")),
        FakeReply(completion_text="invalid semantic payload"),
    ])
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    owner = OwnedBenchmarkProducer(
        plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="offline-accounting-test",
    )
    completed = await owner.execute()
    report = await audit_archive(
        completed.directory, expected_plan=plan, catalog=CATALOG, replay_origin=ORIGIN,
    )
    cell, = report["cells"]
    assert cell["status"] == "failed"
    assert cell["resolved_run_id"] == completed.verified.attempts[-1].record.run_id
    for projected, original in zip(cell["attempts"], completed.verified.attempts, strict=True):
        assert projected["run_id"] == original.record.run_id
        assert projected["retry_of_run_id"] == original.record.retry_of_run_id
        assert projected["failure_class"] == original.record.failure_class
        assert projected["usage"] == original.record.usage.model_dump(mode="json")
    assert report["manifest_sha256"] == completed.manifest_sha256
    assert len(adapter.received) == 2  # Inspection made no additional calls.


@pytest.mark.parametrize("fault", ["origin", "plan", "source"])
async def test_independent_plan_source_and_origin_are_required(packet, fault):
    archive, _path, plan, _reservation = packet
    origin = ORIGIN
    if fault == "origin":
        origin = origin.replace(year=2025)
    elif fault == "plan":
        plan = FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=tuple(reversed(plan.configs)))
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
        document["schema_version"] = "7.0.0"
        target.write_text(json.dumps(document))
    elif fault == "config_version":
        document = json.loads(path.read_bytes())
        document["configs"][0]["schema_version"] = "7.0.0"
        path.write_text(json.dumps(document))
    elif fault == "duplicate_plan_key":
        path.write_text('{"policy_version":"sensitive-fixture","policy_version":"duplicate"}')
    else:
        path = path.parent / "sensitive-fixture-missing"
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    output = capsys.readouterr().out
    assert json.loads(output)["status"] == "rejected"
    assert "sensitive-fixture" not in output


@pytest.mark.parametrize("document", [[], None, "sensitive-fixture"])
def test_cli_rejects_nonobject_manifest_without_traceback(packet, monkeypatch, capsys, document):
    archive, path, _plan, _reservation = packet
    (archive / "manifest.json").write_text(json.dumps(document))
    monkeypatch.setattr(sys, "argv", arguments(archive, path))
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"status": "rejected", "exception_kind": "TypeError"}
    assert not captured.err
