"""Offline sizing regressions use token counters, never tokenizer/model/DB execution."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from local_common_dry_fixtures import retain_scripted_inputs
from test_local_tool_codec import request

from incident_platform.experiments import actions_preflight as preflight
from incident_platform.experiments.local_common_profile import (
    DECLARATIONS,
    profile_settings_version,
)
from incident_platform.inference.local_tool_transformers import MODEL


def captures(tmp_path):
    directory, snapshot = tmp_path / "captures", tmp_path / "snapshot"
    snapshot.mkdir()
    original = request().model_copy(update={"model": MODEL, "tools": DECLARATIONS})
    original = original.model_copy(update={"settings": original.settings.model_copy(update={
        "settings_version": profile_settings_version(), "temperature": 0.0,
        "seed": None, "top_p": None, "max_output_tokens": 1536})})
    for index, cell in enumerate((1, 3)):
        for operations in preflight.OPERATIONS:
            retain_scripted_inputs(directory / f"b2-cell-{cell}-{'-'.join(operations)}.json",
                producer="real_postgresql_profile_test", case=preflight.CASES[index][0],
                operations=operations, requests=(original,) * (len(operations) + 1))
    return directory, snapshot


@pytest.mark.parametrize("platform_name", ["posix", "nt"])
def test_complete_actual_identity_paths_are_measured_without_inference(
    tmp_path, monkeypatch, platform_name
):
    from incident_platform.inference import local_tool_transformers

    # Only the adapter's OS view changes; pathlib and the host platform stay real.
    monkeypatch.setattr(local_tool_transformers, "os", SimpleNamespace(name=platform_name))
    directory, snapshot = captures(tmp_path)
    report = preflight.measure(directory, snapshot, lambda _: 7)
    if platform_name == "nt":
        with pytest.raises(ValueError, match="POSIX local interpreter"):
            local_tool_transformers.LocalToolTransformersAdapter(
                python=Path("missing-interpreter"), snapshot=snapshot,
                registry=preflight.transport_registry(), declarations=DECLARATIONS)
    assert len(report["rows"]) == 10
    assert report["model_calls"] == 0 and report["model_loaded"] is False
    for row in report["rows"]:
        for size in row["requests"]:
            assert size["input_tokens"] == 7 and size["worker_bytes"] > 0


@pytest.mark.parametrize("fault", ["missing", "extra", "identity", "partial", "native", "scope",
    "operations", "model_calls", "char_limit", "token_limit", "unknown_tokens", "worker_bytes"])
def test_invalid_or_overflow_paths_fail_closed(tmp_path, monkeypatch, fault):
    directory, snapshot = captures(tmp_path)
    path = next(directory.iterdir())
    value = json.loads(path.read_text())
    counter = lambda _: 7
    if fault == "missing":
        path.unlink()
    elif fault == "extra":
        (directory / "extra.json").write_text("{}")
    elif fault == "identity":
        value["rendering_identity"]["python"] = "other"
    elif fault == "partial":
        value["requests"] = []
    elif fault == "native":
        value["native_inputs"][0]["messages"][0]["content"] = "changed"
    elif fault == "scope":
        value["production_authority"] = True
    elif fault == "operations":
        value["operations"] = []
    elif fault == "model_calls":
        value["model_calls_executed"] = False
    elif fault == "char_limit":
        monkeypatch.setattr("incident_platform.inference.local_tool_transformers.MAX_INPUT_CHARS", 1)
    elif fault == "token_limit":
        counter = lambda _: preflight._local_tool_worker.MAX_INPUT_TOKENS + 1
    elif fault == "unknown_tokens":
        counter = lambda _: False
    else:
        monkeypatch.setattr(preflight._local_tool_worker, "MAX_REQUEST_BYTES", 1)
    if fault not in ("missing", "extra"):
        path.write_text(json.dumps(value))
    from incident_platform.inference.port import InferenceRequestError
    with pytest.raises(InferenceRequestError if fault == "char_limit" else ValueError):
        preflight.measure(directory, snapshot, counter)


def test_tokenizer_entrypoint_never_loads_weights_and_checks_architecture(monkeypatch, tmp_path):
    directory, snapshot = captures(tmp_path)
    (snapshot / "config.json").write_text('{"max_position_embeddings":32768}')
    monkeypatch.setattr(preflight._local_tool_worker, "check_snapshot", lambda _: None)
    calls = []
    def tokenizer(path, **options):
        calls.append((path, options))
        return SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2])
    monkeypatch.setattr(preflight.importlib, "import_module", lambda name:
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer)))
    report = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["preflight", "--directory", str(directory),
        "--snapshot", str(snapshot), "--report", str(report)])
    preflight.main()
    assert calls == [(snapshot, {"local_files_only": True, "trust_remote_code": False, "token": False})]
    assert json.loads(report.read_text())["model_loaded"] is False
    (snapshot / "config.json").write_text('{"max_position_embeddings":100}')
    with pytest.raises(SystemExit):
        preflight.main()
    assert len(calls) == 1


def test_sizing_still_requires_actual_snapshot_directory(tmp_path):
    directory, snapshot = captures(tmp_path)
    snapshot.rmdir()
    with pytest.raises(ValueError, match="snapshot directory"):
        preflight.measure(directory, snapshot, lambda _: 7)
