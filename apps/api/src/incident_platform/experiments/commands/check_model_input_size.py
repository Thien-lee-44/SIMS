"""Count how many tokens each model input would use."""

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.inputs.model_tool_settings import (
    installed_sources,
    transport_registry,
)
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import InferenceRequest
from incident_platform.inference.transformers_tool_adapter import native_input_size
from incident_platform.inference.transformers_tool_messages import TransformersToolCodec
from incident_platform.inference.transformers_tool_settings import native_rendering_identity
from incident_platform.tools.source_contracts import SOURCE_TOOL_DECLARATIONS

OPERATIONS = (("sop.evaluate",), ("sop.missing",), ("dt.retrieve",),
              ("dt.retrieve", "sop.evaluate"), ("sop.evaluate", "dt.retrieve"))


def _read_object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("expected a JSON object")
    return value


def input_file_name(case_id: str, operations: tuple[str, ...]) -> str:
    return f"b2_{case_id}_{'_'.join(operations)}.json"


def measure(
    directory: Path,
    model_files: Path,
    count: Callable[[dict[str, JsonValue]], int],
    *,
    repository: Path,
) -> dict[str, object]:
    if not model_files.is_dir():
        raise ValueError("provide a directory with the model files")
    cases = installed_sources(repository)
    expected = {
        input_file_name(case.scenario_id, operations): (operations, case.scenario_id)
        for case in cases for operations in OPERATIONS
    }
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != set(expected):
        raise ValueError(f"Provide the {len(expected)} saved input files for the selected cases.")
    registry = transport_registry()
    codec = TransformersToolCodec(registry, SOURCE_TOOL_DECLARATIONS)
    identity = native_rendering_identity(registry, SOURCE_TOOL_DECLARATIONS)
    rows: list[dict[str, object]] = []
    for name, (operations, case) in sorted(expected.items()):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError("the input must be a regular file under 8 MB")
        raw = path.read_bytes()
        saved_inputs = _read_object(strict_json_loads(raw))
        if (saved_inputs.get("scope") != "synthetic_scripted_no_model_dry_inputs"
                or saved_inputs.get("producer") != "real_postgresql_profile_test"
                or saved_inputs.get("production_authority") is not False
                or type(saved_inputs.get("model_calls_executed")) is not int
                or saved_inputs.get("model_calls_executed") != 0
                or saved_inputs.get("operations") != list(operations) or saved_inputs.get("case") != case
                or json.dumps(saved_inputs.get("rendering_identity"), sort_keys=True)
                != json.dumps(identity, sort_keys=True)):
            raise ValueError("the saved test inputs do not match the installed model settings")
        requests, native = saved_inputs.get("requests"), saved_inputs.get("native_inputs")
        if (not isinstance(requests, list) or not isinstance(native, list)
                or len(requests) != len(operations) + 1 or len(native) != len(requests)):
            raise ValueError("incomplete scripted continuation path")
        sizes = []
        for value, recorded_native in zip(requests, native, strict=True):
            request = InferenceRequest.model_validate(value)
            native_input = codec.payload(request)
            if json.dumps(native_input, sort_keys=True) != json.dumps(recorded_native, sort_keys=True):
                raise ValueError("native input differs from original request rendering")
            # Invoke actual admission without generating or creating a child.
            admitted_chars = native_input_size(request, registry=registry,
                                              declarations=SOURCE_TOOL_DECLARATIONS, codec=codec,
                                              rendering=identity)
            worker = json.dumps({"model_files": str(model_files.resolve()), **native_input,
                                 "max_new_tokens": request.settings.max_output_tokens}).encode()
            tokens = count(native_input)
            if (type(tokens) is not int or not 1 <= tokens <= _transformers_tool_worker.MAX_INPUT_TOKENS
                    or len(worker) > _transformers_tool_worker.MAX_REQUEST_BYTES):
                raise ValueError("the model input exceeds the token or byte limit")
            sizes.append({"original_chars": request.input_size(),
                          "native_chars": len(json.dumps(native_input, ensure_ascii=False)),
                          "admitted_chars": admitted_chars, "worker_bytes": len(worker),
                          "input_tokens": tokens})
        rows.append({"file": name, "sha256": hash_bytes(raw), "requests": sizes})
    return {"scope": "Token counts from saved test requests",
            "model_calls": 0, "model_loaded": False, "production_authority": False,
            "rendering_identity": identity, "rows": rows,
            "input_token_cap": _transformers_tool_worker.MAX_INPUT_TOKENS,
            "output_token_cap": _transformers_tool_worker.MAX_OUTPUT_TOKENS,
            "output_sizing": "The worker limits output to the token cap shown here."}


MODEL_INPUT_CHECK_FAILED: Final = "failed"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", type=Path, default=Path("."),
        help="Folder with the selected source profile. The default is the current folder.",
    )
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--model-files", metavar="DIRECTORY", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _transformers_tool_worker.check_model_files(args.model_files)
        config = _read_object(strict_json_loads((args.model_files / "config.json").read_bytes()))
        maximum = config.get("max_position_embeddings")
        if (type(maximum) is not int
                or _transformers_tool_worker.MAX_INPUT_TOKENS + _transformers_tool_worker.MAX_OUTPUT_TOKENS > maximum):
            raise ValueError("selected sequence exceeds pinned architecture context")
        sdk = importlib.import_module("transformers")
        tokenizer = sdk.AutoTokenizer.from_pretrained(args.model_files, local_files_only=True,
                                                      trust_remote_code=False, token=False)

        def count(native: dict[str, JsonValue]) -> int:
            tokens = tokenizer.apply_chat_template(native["messages"], tools=native["tools"],
                add_generation_prompt=True, tokenize=True, return_dict=False)
            if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                raise ValueError("tokenizer did not return actual token IDs")
            return len(tokens)

        report = measure(args.directory, args.model_files, count, repository=args.repository)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    # The tokenizer can raise errors with paths or keys. Report the error type.
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": MODEL_INPUT_CHECK_FAILED, "exception_kind": type(exc).__name__, "model_calls": 0}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
