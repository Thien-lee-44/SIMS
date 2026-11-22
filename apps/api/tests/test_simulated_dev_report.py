"""Reproduce the retained engineering evidence without dispatching inference."""

import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from incident_platform.experiments.simulated_dev import SimulatedHandoffAdapter

REPOSITORY = Path(__file__).resolve().parents[3]
REPORT = REPOSITORY / "experiments/simulated-dev-r1"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dev_report_reproduction", REPORT / "reproduce.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def test_complete_packet_reproduces_exact_analyses_without_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    async def forbidden_dispatch(*args: object, **kwargs: object) -> None:
        pytest.fail("Offline inspection must not dispatch reasoning inference")

    monkeypatch.setattr(SimulatedHandoffAdapter, "generate", forbidden_dispatch)
    module = _module()
    output = tmp_path / "analyses"
    await module.reproduce(REPOSITORY, REPORT / "campaign.zip", REPORT / "analyses.zip", output)
    with zipfile.ZipFile(REPORT / "analyses.zip") as archive:
        assert len(archive.namelist()) == 12
        for name in archive.namelist():
            assert (output / name).read_bytes() == archive.read(name)
    stdout = capsys.readouterr().out
    assert "Fresh offline assessor invocations: 72" in stdout
    assert "Exact retained analyses reproduced: 12" in stdout
    assert "No model quality" in stdout
    assert "accuracy" not in stdout and "correctness" not in stdout
    assert "handoff_rate" not in stdout


async def test_corrupt_transport_packet_fails_before_output(tmp_path: Path) -> None:
    module = _module()
    packet = tmp_path / "campaign.zip"
    packet.write_bytes(b"not the retained packet")
    output = tmp_path / "analyses"
    with pytest.raises(ValueError, match="Recorded bytes changed: campaign.zip"):
        await module.reproduce(REPOSITORY, packet, REPORT / "analyses.zip", output)
    assert not output.exists()


def test_retained_review_source_rejects_unknown_identity() -> None:
    assert _module().RetainedReviews(REPOSITORY).read_review("not-selected") is None
