"""Portable local-model contracts, SDK doubles, and native host-capability refusal."""

import json
import os
import sys
from pathlib import Path

import pytest

from incident_platform.experiments.pilot_archive import verify_batch_export_v2
from incident_platform.inference import _local_worker
from incident_platform.inference.local_transformers import (
    LocalTransformersAdapter,
)


def test_pinned_snapshot_rejects_changed_and_unindexed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    monkeypatch.setattr(
        _local_worker, "MODEL_FILES", {"model": hashlib.sha256(b"safe").hexdigest()}
    )
    (tmp_path / "model").write_bytes(b"safe")
    _local_worker.check_snapshot(tmp_path)
    (tmp_path / "model").write_bytes(b"other")
    with pytest.raises(ValueError, match="bytes"):
        _local_worker.check_snapshot(tmp_path)
    (tmp_path / "extra.py").write_text("untrusted")
    with pytest.raises(ValueError, match="file set"):
        _local_worker.check_snapshot(tmp_path)


@pytest.mark.parametrize(
    "tokens,maximum,eos", [(11, 4, True), (11, 4, False), (4097, 4, False), (11, 257, False)]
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
        float32="float32",
        set_num_threads=lambda n: observed.update(threads=n),
        set_num_interop_threads=lambda n: observed.update(interop=n),
        inference_mode=nullcontext,
    )
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
    )
    monkeypatch.setattr(
        _local_worker.importlib,
        "import_module",
        lambda name: {"torch": torch, "transformers": transformers}[name],
    )
    monkeypatch.setattr(
        _local_worker.importlib.metadata, "version", lambda name: _local_worker.RUNTIME[name]
    )
    monkeypatch.setattr(_local_worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(_local_worker, "check_snapshot", lambda path: None)
    doc = {
        "snapshot": str(tmp_path),
        "messages": [{"role": "user", "content": "input"}],
        "max_new_tokens": maximum,
    }
    if tokens > 4096 or maximum > 256:
        with pytest.raises(ValueError, match="token budget"):
            _local_worker.execute(doc)
        assert "model" not in observed
        return
    result = _local_worker.execute(doc)
    assert result["completion"] == "  ```json\n{}\n```  "
    assert result["input_tokens"] == 11 and result["output_tokens"] == 3
    assert result["finish_reason"] == ("eos" if eos else "length")
    assert observed["threads"] == 2 and observed["interop"] == 1
    assert observed["model"] == {
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "dtype": "float32",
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
    monkeypatch.setattr(_local_worker.platform, "python_version", lambda: "0.0.0")
    with pytest.raises(ValueError, match="Python"):
        _local_worker.execute({})
    monkeypatch.setattr(_local_worker.platform, "python_version", lambda: "3.12.14")
    monkeypatch.setattr(_local_worker.importlib.metadata, "version", lambda name: "0.0.0")
    with pytest.raises(ValueError, match="runtime"):
        _local_worker.execute({})


def test_retained_real_local_smoke_is_exact_and_failure_preserving(tmp_path: Path) -> None:
    import hashlib
    import zipfile

    root = Path(__file__).resolve().parents[3]
    packet = root / "experiments/local-model-smoke-r1/retained.zip"
    assert (
        hashlib.sha256(packet.read_bytes()).hexdigest()
        == "9ad7729684a2f16a78b347f1c63ec6cf84d138f785b03e9c48908272c0edcad0"
    )
    with zipfile.ZipFile(packet) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        for name in archive.namelist():
            relative = Path(name)
            assert not relative.is_absolute() and ".." not in relative.parts
            target = tmp_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    manifest = verify_batch_export_v2(tmp_path / "bundle")
    assert len(manifest.runs) == 2 and not manifest.missing_or_unexecuted
    total = 0
    for name in manifest.runs:
        record = json.loads((tmp_path / "bundle" / name).read_bytes())
        assert record["configuration"] == "B1" and record["failure_class"] == "invalid_output"
        assert (
            record["retry_of_run_id"] is None and record["usage"]["provider_cost"]["amount"] is None
        )
        total += record["usage"]["llm_calls"]["value"]
        assert record["usage"]["input_tokens"]["value"] in (1089, 1052)
        assert record["usage"]["output_tokens"]["value"] in (190, 195)
        raw = (tmp_path / "bundle" / record["artifact_refs"]["raw_output"]).read_text()
        assert raw.startswith("```json") and raw.endswith("```")
    assert total == 2


def test_structurally_valid_output_remains_a_pilot_check() -> None:
    from test_structured_output_contract import CONTEXT, fixture

    from incident_platform.experiments.local_smoke import _PilotValidator

    result = _PilotValidator().validate(
        json.dumps(fixture("human_handoff")),
        run_id=CONTEXT.run_id,
        incident_id=CONTEXT.incident_id,
        delivered_evidence_ids=CONTEXT.delivered_evidence_ids,
    )
    assert result.is_valid and result.terminal_outcome == "human_handoff"


def test_worker_main_byte_budget_and_json_transport(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io
    from types import SimpleNamespace

    monkeypatch.setattr(
        _local_worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b'{"probe":true}'))
    )
    monkeypatch.setattr(_local_worker, "execute", lambda doc: {"retained": doc})
    _local_worker.main()
    assert json.loads(capsys.readouterr().out) == {"retained": {"probe": True}}
    monkeypatch.setattr(
        _local_worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b"x" * 131073))
    )
    with pytest.raises(ValueError, match="too large"):
        _local_worker.main()


def test_explicit_cli_forwards_paths_without_a_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.experiments import local_smoke

    received = []

    async def fake(**kwargs: object) -> None:
        received.append(kwargs)

    monkeypatch.setattr(local_smoke, "execute_smoke", fake)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "local_smoke",
            "--execute-local",
            "--scenarios",
            str(tmp_path),
            "--python",
            sys.executable,
            "--snapshot",
            str(tmp_path),
            "--output",
            str(tmp_path / "new"),
        ],
    )
    local_smoke.main()
    assert received == [
        {
            "scenarios": tmp_path,
            "python": Path(sys.executable),
            "snapshot": tmp_path,
            "output": tmp_path / "new",
        }
    ]


def test_actual_host_capability_without_dispatch(tmp_path: Path) -> None:
    """Windows executes the real refusal branch, not a fake POSIX subprocess."""
    if os.name == "posix":
        worker = LocalTransformersAdapter(python=Path(sys.executable), snapshot=tmp_path)
        assert not worker._active
    else:
        with pytest.raises(ValueError, match="POSIX local interpreter"):
            LocalTransformersAdapter(python=Path(sys.executable), snapshot=tmp_path)


def test_non_posix_refused_before_path_access_or_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from incident_platform.inference import local_transformers

    # Replace only the adapter's OS view; never pretend real Windows processes are POSIX.
    monkeypatch.setattr(local_transformers, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="POSIX local interpreter"):
        LocalTransformersAdapter(python=Path("missing-python"), snapshot=Path("missing-model"))


async def test_windows_cleanup_refuses_without_process_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock

    from incident_platform.inference import local_transformers

    process = Mock(spec=asyncio.subprocess.Process)
    monkeypatch.setattr(local_transformers, "sys", SimpleNamespace(platform="win32"))
    with pytest.raises(RuntimeError, match="requires POSIX"):
        await local_transformers._stop(process)
    assert process.mock_calls == []
