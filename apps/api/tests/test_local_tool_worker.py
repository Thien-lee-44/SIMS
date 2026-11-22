"""Portable local-model contracts, SDK doubles, and native host-capability refusal."""

import os
import sys
from pathlib import Path

import pytest
from test_local_tool_codec import DECLARATIONS, registry

from incident_platform.inference import _local_tool_worker
from incident_platform.inference.local_tool_transformers import LocalToolTransformersAdapter


def test_pinned_snapshot_rejects_changed_and_unindexed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    monkeypatch.setattr(
        _local_tool_worker, "MODEL_FILES", {"model": hashlib.sha256(b"safe").hexdigest()}
    )
    (tmp_path / "model").write_bytes(b"safe")
    _local_tool_worker.check_snapshot(tmp_path)
    (tmp_path / "model").write_bytes(b"other")
    with pytest.raises(ValueError, match="bytes"):
        _local_tool_worker.check_snapshot(tmp_path)
    (tmp_path / "extra.py").write_text("untrusted")
    with pytest.raises(ValueError, match="file set"):
        _local_tool_worker.check_snapshot(tmp_path)


@pytest.mark.parametrize(
    "tokens,maximum,eos", [(11, 4, True), (11, 4, False), (24576, 1536, True), (24577, 4, False), (11, 1537, False)]
)
def test_optional_sdk_mapping_without_importing_a_real_sdk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    maximum: int,
    eos: bool,
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from typing import Any  # Deterministic SDK doubles expose tensor-like dynamic interfaces.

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
        bfloat16="bfloat16",
        set_num_threads=lambda n: observed.update(threads=n),
        set_num_interop_threads=lambda n: observed.update(interop=n),
        inference_mode=nullcontext,
    )
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setattr(
        _local_tool_worker.importlib,
        "import_module",
        lambda name: {"torch": torch, "transformers": transformers}[name],
    )
    monkeypatch.setattr(
        _local_tool_worker.importlib.metadata,
        "version",
        lambda name: _local_tool_worker.RUNTIME[name],
    )
    monkeypatch.setattr(_local_tool_worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(_local_tool_worker, "check_snapshot", lambda path: None)
    doc = {
        "snapshot": str(tmp_path),
        "messages": [{"role": "user", "content": "input"}],
        "tools": [{"type": "function", "function": {"name": "source.sop.evaluate"}}],
        "max_new_tokens": maximum,
    }
    if tokens > 24576 or maximum > 1536:
        with pytest.raises(ValueError, match="token budget"):
            _local_tool_worker.execute(doc)
        assert "model" not in observed
        return
    result = _local_tool_worker.execute(doc)
    assert result["completion"] == "  ```json\n{}\n```  "
    assert result["input_tokens"] == tokens and result["output_tokens"] == 3
    assert result["finish_reason"] == ("eos" if eos else "length")
    assert observed["template"]["tools"] == doc["tools"]
    assert observed["threads"] == 2 and observed["interop"] == 1
    assert observed["model"] == {
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "dtype": "bfloat16",
    }
    assert (
        observed["generate"]["do_sample"] is False and observed["generate"]["temperature"] is None
    )
    assert observed["generate"]["top_p"] is None and observed["generate"]["top_k"] is None
    assert observed["decode"] == {
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }


def test_worker_runtime_mismatch_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_local_tool_worker.platform, "python_version", lambda: "0.0.0")
    with pytest.raises(ValueError, match="Python"):
        _local_tool_worker.execute({})
    monkeypatch.setattr(_local_tool_worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(_local_tool_worker.importlib.metadata, "version", lambda name: "0.0.0")
    with pytest.raises(ValueError, match="runtime"):
        _local_tool_worker.execute({})


def test_actual_host_capability_without_dispatch(tmp_path: Path) -> None:
    """Windows executes the real refusal branch, not a fake POSIX subprocess."""
    if os.name == "posix":
        worker = LocalToolTransformersAdapter(
            python=Path(sys.executable),
            snapshot=tmp_path,
            registry=registry(),
            declarations=DECLARATIONS,
        )
        assert not worker._active
    else:
        with pytest.raises(ValueError, match="POSIX local interpreter"):
            LocalToolTransformersAdapter(
                python=Path(sys.executable),
                snapshot=tmp_path,
                registry=registry(),
                declarations=DECLARATIONS,
            )


def test_non_posix_refused_before_path_access_or_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from incident_platform.inference import local_tool_transformers

    # Replace only the adapter's OS view; never pretend real Windows processes are POSIX.
    monkeypatch.setattr(local_tool_transformers, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="POSIX local interpreter"):
        LocalToolTransformersAdapter(
            python=Path("missing-python"),
            snapshot=Path("missing-model"),
            registry=registry(),
            declarations=DECLARATIONS,
        )


async def test_windows_cleanup_refuses_without_process_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock

    from incident_platform.inference import local_tool_transformers

    process = Mock(spec=asyncio.subprocess.Process)
    monkeypatch.setattr(local_tool_transformers, "sys", SimpleNamespace(platform="win32"))
    with pytest.raises(RuntimeError, match="requires POSIX"):
        await local_tool_transformers._stop(process)
    assert process.mock_calls == []


@pytest.mark.parametrize("oversized", [False, True])
def test_worker_stdio_boundary_is_bounded_and_preserves_reply(monkeypatch, oversized):
    import io
    import json
    from types import SimpleNamespace

    observed = []

    def execute(document):
        observed.append(document)
        return {"completion": "  λ\n", "input_tokens": 3}

    output = io.StringIO()
    monkeypatch.setattr(_local_tool_worker, "execute", execute)
    monkeypatch.setattr(
        _local_tool_worker,
        "sys",
        SimpleNamespace(
            stdin=SimpleNamespace(
                buffer=io.BytesIO(b"x" * 524289 if oversized else b'{"fixture":true}')
            ),
            stdout=output,
        ),
    )
    if oversized:
        with pytest.raises(ValueError, match="too large"):
            _local_tool_worker.main()
        assert observed == [] and output.getvalue() == ""
    else:
        _local_tool_worker.main()
        assert observed == [{"fixture": True}]
        assert json.loads(output.getvalue()) == {"completion": "  λ\n", "input_tokens": 3}
