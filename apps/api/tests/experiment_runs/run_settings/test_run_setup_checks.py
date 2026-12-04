"""Check input size limits with a test token counter."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scripted_model_runs import save_scripted_inputs
from test_transformers_tool_messages import request

from incident_platform.experiments.commands import check_model_input_size as size_check
from incident_platform.experiments.inputs.model_tool_settings import (
    installed_sources,
    installed_tool_settings_id,
)
from incident_platform.inference.transformers_tool_adapter import MODEL
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS

ROOT = Path(__file__).resolve().parents[5]


def save_sample_requests(tmp_path):
    directory, model_folder = tmp_path / "model_requests", tmp_path / "model_files"
    model_folder.mkdir()
    original = request().model_copy(update={"model": MODEL, "tools": SOURCE_TOOL_DECLARATIONS})
    original = original.model_copy(update={"settings": original.settings.model_copy(update={
        "settings_id": installed_tool_settings_id(), "temperature": 0.0,
        "seed": None, "top_p": None, "max_output_tokens": 1536})})
    for case in installed_sources(ROOT):
        for operations in size_check.OPERATIONS:
            save_scripted_inputs(directory / size_check.input_file_name(case.scenario_id, operations),
                producer="real_postgresql_profile_test", case=case.scenario_id,
                operations=operations, requests=(original,) * (len(operations) + 1))
    return directory, model_folder


def test_tokenizer_reports_sizes_for_all_saved_calls(tmp_path):
    directory, model_folder = save_sample_requests(tmp_path)
    report = size_check.measure(directory, model_folder, lambda _: 7, repository=ROOT)
    assert {row["file"] for row in report["rows"]} == {path.name for path in directory.iterdir()}
    assert report["model_calls"] == 0 and report["model_loaded"] is False
    for row in report["rows"]:
        for size in row["requests"]:
            assert size["input_tokens"] == 7 and size["worker_bytes"] > 0


def test_tool_adapter_requires_process_group_support(tmp_path, monkeypatch):
    from incident_platform.inference import transformers_tool_adapter

    interpreter = tmp_path / "python"
    interpreter.touch()
    monkeypatch.setattr(transformers_tool_adapter, "os", SimpleNamespace(name="unsupported"))
    with pytest.raises(ValueError, match="needs support for process groups"):
        transformers_tool_adapter.TransformersToolAdapter(
            python=interpreter, model_files=tmp_path,
            registry=size_check.transport_registry(), declarations=SOURCE_TOOL_DECLARATIONS,
        )


@pytest.mark.parametrize("fault", ["missing", "extra", "identity", "partial", "native", "scope",
    "operations", "model_calls", "char_limit", "token_limit", "unknown_tokens", "worker_bytes"])
def test_invalid_or_overflow_paths_fail_closed(tmp_path, monkeypatch, fault):
    directory, model_folder = save_sample_requests(tmp_path)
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
        monkeypatch.setattr("incident_platform.inference.transformers_tool_adapter.MAX_INPUT_CHARS", 1)
    elif fault == "token_limit":
        counter = lambda _: size_check._transformers_tool_worker.MAX_INPUT_TOKENS + 1
    elif fault == "unknown_tokens":
        counter = lambda _: False
    else:
        monkeypatch.setattr(size_check._transformers_tool_worker, "MAX_REQUEST_BYTES", 1)
    if fault not in ("missing", "extra"):
        path.write_text(json.dumps(value))
    from incident_platform.inference.port import InferenceRequestError
    with pytest.raises(InferenceRequestError if fault == "char_limit" else ValueError):
        size_check.measure(directory, model_folder, counter, repository=ROOT)


def test_tokenizer_entrypoint_never_loads_weights_and_checks_architecture(monkeypatch, tmp_path):
    directory, model_folder = save_sample_requests(tmp_path)
    (model_folder / "config.json").write_text('{"max_position_embeddings":32768}')
    monkeypatch.setattr(size_check._transformers_tool_worker, "check_model_files", lambda _: None)
    calls = []
    def tokenizer(path, **options):
        calls.append((path, options))
        return SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2])
    monkeypatch.setattr(size_check.importlib, "import_module", lambda name:
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer)))
    report = tmp_path / "report.json"
    monkeypatch.setattr("sys.argv", ["preflight", "--repository", str(ROOT), "--directory", str(directory),
        "--model-files", str(model_folder), "--report", str(report)])
    size_check.main()
    assert calls == [(model_folder, {"local_files_only": True, "trust_remote_code": False, "token": False})]
    assert json.loads(report.read_text())["model_loaded"] is False
    (model_folder / "config.json").write_text('{"max_position_embeddings":100}')
    with pytest.raises(SystemExit):
        size_check.main()
    assert len(calls) == 1



def test_input_size_check_requires_the_installed_model_folder(tmp_path):
    directory, model_folder = save_sample_requests(tmp_path)
    model_folder.rmdir()
    with pytest.raises(ValueError, match="a directory with the model files"):
        size_check.measure(directory, model_folder, lambda _: 7, repository=ROOT)
