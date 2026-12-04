"""Check both model workers with fake model packages."""

import hashlib
import io
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from test_transformers_tool_messages import DECLARATIONS, registry

from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.contracts.source_operations import SOP_CHECK_TOOL
from incident_platform.inference import (
    _transformers_tool_worker,
    _transformers_worker,
    transformers_adapter,
    transformers_tool_adapter,
)


@dataclass(frozen=True)
class WorkerSetup:
    worker: ModuleType
    adapter: ModuleType
    dtype: str
    max_input: int
    max_output: int
    max_bytes: int
    handles_tools: bool = False

    def open(self, interpreter: Path, model_files: Path):
        if self.handles_tools:
            return transformers_tool_adapter.TransformersToolAdapter(
                python=interpreter, model_files=model_files,
                registry=registry(), declarations=DECLARATIONS,
            )
        return transformers_adapter.TransformersAdapter(python=interpreter, model_files=model_files)


TEXT = WorkerSetup(_transformers_worker, transformers_adapter, "float32", 4096, 256, 131072)
TOOLS = WorkerSetup(
    _transformers_tool_worker, transformers_tool_adapter, "bfloat16", 24576, 1536, 524288, True,
)


@pytest.fixture(params=[TEXT, TOOLS], ids=["text-worker", "tool-worker"])
def worker_setup(request: pytest.FixtureRequest) -> WorkerSetup:
    return request.param


def test_worker_rejects_changed_or_extra_model_files(
    worker_setup: WorkerSetup,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        worker_setup.worker, "MODEL_FILES", {"model": hashlib.sha256(b"safe").hexdigest()}
    )
    (tmp_path / "model").write_bytes(b"safe")
    worker_setup.worker.check_model_files(tmp_path)
    (tmp_path / "model").write_bytes(b"other")
    with pytest.raises(ValueError, match="model file contents have changed"):
        worker_setup.worker.check_model_files(tmp_path)
    (tmp_path / "extra.py").write_text("untrusted")
    with pytest.raises(ValueError, match="wrong set of model files"):
        worker_setup.worker.check_model_files(tmp_path)


@pytest.mark.parametrize(("worker_setup", "tokens", "maximum", "eos"), [
    pytest.param(TEXT, 11, 4, True, id="text-end-token"),
    pytest.param(TEXT, 11, 4, False, id="text-length-limit"),
    pytest.param(TEXT, 4097, 4, False, id="text-input-over-limit"),
    pytest.param(TEXT, 11, 257, False, id="text-output-over-limit"),
    pytest.param(TOOLS, 11, 4, True, id="tool-end-token"),
    pytest.param(TOOLS, 11, 4, False, id="tool-length-limit"),
    pytest.param(TOOLS, 24576, 1536, True, id="tool-at-input-and-output-limit"),
    pytest.param(TOOLS, 24577, 4, False, id="tool-input-over-limit"),
    pytest.param(TOOLS, 11, 1537, False, id="tool-output-over-limit"),
])
def test_worker_passes_safe_settings_to_the_model(
    worker_setup: WorkerSetup,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    maximum: int,
    eos: bool,
) -> None:
    observed: dict[str, Any] = {}

    class Tensor:
        shape = (3,)

        def __getitem__(self, key: object) -> object:
            return 151645 if eos else 7

    class Output:
        def __getitem__(self, key: object) -> Tensor:
            return Tensor()

    class Tokenizer:
        def apply_chat_template(self, messages: object, **kwargs: object) -> dict[str, object]:
            observed["template"] = kwargs
            return {"input_ids": SimpleNamespace(shape=(1, tokens))}

        def decode(self, values: object, **kwargs: object) -> str:
            observed["decode"] = kwargs
            return "  ```json\n{}\n```  "

    class Model:
        generation_config = SimpleNamespace(eos_token_id=[151645])

        def eval(self) -> "Model":
            return self

        def generate(self, **kwargs: object) -> Output:
            observed["generate"] = kwargs
            return Output()

    def load_tokenizer(path: Path, **kwargs: object) -> Tokenizer:
        observed["tokenizer"] = kwargs
        return Tokenizer()

    def load_model(path: Path, **kwargs: object) -> Model:
        observed["model"] = kwargs
        return Model()

    torch = SimpleNamespace(
        float32="float32", bfloat16="bfloat16",
        set_num_threads=lambda n: observed.update(threads=n),
        set_num_interop_threads=lambda n: observed.update(interop=n),
        inference_mode=nullcontext,
    )
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setattr(
        worker_setup.worker.importlib,
        "import_module",
        lambda name: {"torch": torch, "transformers": transformers}[name],
    )
    monkeypatch.setattr(
        worker_setup.worker.importlib.metadata, "version", lambda name: worker_setup.worker.RUNTIME[name]
    )
    monkeypatch.setattr(worker_setup.worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(worker_setup.worker, "check_model_files", lambda path: None)
    doc = {
        "model_files": str(tmp_path),
        "messages": [{"role": "user", "content": "input"}],
        "max_new_tokens": maximum,
    }
    if worker_setup.handles_tools:
        doc["tools"] = [{"type": "function", "function": {"name": SOP_CHECK_TOOL}}]
    if tokens > worker_setup.max_input or maximum > worker_setup.max_output:
        with pytest.raises(ValueError, match="token budget"):
            worker_setup.worker.execute(doc)
        assert "model" not in observed
        return
    result = worker_setup.worker.execute(doc)
    assert result["completion"] == "  ```json\n{}\n```  "
    assert result["input_tokens"] == tokens and result["output_tokens"] == 3
    assert result["finish_reason"] == ("eos" if eos else "length")
    if worker_setup.handles_tools:
        assert observed["template"]["tools"] == doc["tools"]
    assert observed["threads"] == 2 and observed["interop"] == 1
    assert observed["model"] == {
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "dtype": worker_setup.dtype,
    }
    assert (
        observed["generate"]["do_sample"] is False and observed["generate"]["temperature"] is None
    )
    assert observed["generate"]["top_p"] is None and observed["generate"]["top_k"] is None
    assert observed["decode"] == {
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }


def test_worker_checks_python_and_model_packages_before_loading(
    worker_setup: WorkerSetup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_setup.worker.platform, "python_version", lambda: "0.0.0")
    with pytest.raises(ValueError, match="Python"):
        worker_setup.worker.execute({})
    monkeypatch.setattr(worker_setup.worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(worker_setup.worker.importlib.metadata, "version", lambda name: "0.0.0")
    with pytest.raises(ValueError, match="runtime"):
        worker_setup.worker.execute({})


def test_model_check_accepts_a_valid_handoff() -> None:
    from test_structured_output_contract import CONTEXT, load_output_example

    from incident_platform.experiments.commands.check_model_installation import _ModelOutputCheck

    result = _ModelOutputCheck().validate(
        json.dumps(load_output_example("human_handoff")),
        run_id=CONTEXT.run_id,
        incident_id=CONTEXT.incident_id,
        delivered_evidence_ids=CONTEXT.delivered_evidence_ids,
    )
    assert result.is_valid and result.final_outcome == HUMAN_HANDOFF


def test_check_command_passes_paths_to_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.experiments.commands import check_model_installation as model_setup_check

    received = []

    async def fake(**kwargs: object) -> None:
        received.append(kwargs)

    monkeypatch.setattr(model_setup_check, "run_model_check", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check-model-installation",
            "--run-installed-model",
            "--scenarios",
            str(tmp_path),
            "--python",
            sys.executable,
            "--model-files",
            str(tmp_path),
            "--output",
            str(tmp_path / "new"),
        ],
    )
    model_setup_check.main()
    assert received == [
        {
            "scenarios": tmp_path,
            "python": Path(sys.executable),
            "model_files": tmp_path,
            "output": tmp_path / "new",
        }
    ]


def test_worker_setup_does_not_start_a_process(tmp_path: Path, worker_setup: WorkerSetup) -> None:
    worker = worker_setup.open(Path(sys.executable), tmp_path)
    assert not worker._active


def test_worker_rejects_unsupported_runtime_before_reading_files(
    worker_setup: WorkerSetup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_setup.adapter, "os", SimpleNamespace(name="unsupported"))
    with pytest.raises(ValueError, match="needs support for process groups"):
        worker_setup.open(Path("missing-python"), Path("missing-model"))


def test_worker_keeps_json_and_rejects_input_over_its_limit(
    worker_setup: WorkerSetup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def run_sample(document):
        seen.append(document)
        return {"completion": "  λ\n", "input_tokens": 3}

    output = io.StringIO()
    stdin = SimpleNamespace(buffer=io.BytesIO(b'{"sample":true}'))
    worker = worker_setup.worker
    monkeypatch.setattr(worker, "execute", run_sample)
    monkeypatch.setattr(worker, "sys", SimpleNamespace(stdin=stdin, stdout=output))
    worker.main()
    assert seen == [{"sample": True}]
    assert json.loads(output.getvalue()) == {"completion": "  λ\n", "input_tokens": 3}

    stdin.buffer = io.BytesIO(b"x" * (worker_setup.max_bytes + 1))
    output.truncate(0)
    with pytest.raises(ValueError, match="too large"):
        worker.main()
    assert seen == [{"sample": True}] and output.getvalue() == ""
