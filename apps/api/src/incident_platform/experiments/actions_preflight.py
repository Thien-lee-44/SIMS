"""Same-runtime scripted-input sizing; tokenizer only, never weights or inference."""

import argparse
import hashlib
import importlib
import json
from collections.abc import Callable
from pathlib import Path

from pydantic import JsonValue

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.actions_smoke import document, write_new
from incident_platform.experiments.local_common_profile import (
    CASES,
    DECLARATIONS,
    transport_registry,
)
from incident_platform.inference import _local_tool_worker
from incident_platform.inference.local_tool_codec import LocalToolCodec
from incident_platform.inference.local_tool_identity import native_rendering_identity
from incident_platform.inference.local_tool_transformers import native_input_size
from incident_platform.inference.model import InferenceRequest

OPERATIONS = (("sop.evaluate",), ("sop.missing",), ("dt.retrieve",),
              ("dt.retrieve", "sop.evaluate"), ("sop.evaluate", "dt.retrieve"))


def measure(directory: Path, snapshot: Path,
            count: Callable[[dict[str, JsonValue]], int]) -> dict[str, object]:
    if not snapshot.is_dir():
        raise ValueError("a local snapshot directory is required")
    expected = {f"b2-cell-{cell}-{'-'.join(operations)}.json": (operations, CASES[index][0])
                for index, cell in enumerate((1, 3)) for operations in OPERATIONS}
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != set(expected):
        raise ValueError("all ten original scripted PostgreSQL paths required")
    registry = transport_registry()
    codec = LocalToolCodec(registry, DECLARATIONS)
    identity = native_rendering_identity(registry, DECLARATIONS)
    rows: list[dict[str, object]] = []
    for name, (operations, case) in sorted(expected.items()):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError("bounded original scripted capture required")
        raw = path.read_bytes()
        capture = document(strict_json_loads(raw))
        if (capture.get("scope") != "synthetic_scripted_no_model_dry_inputs"
                or capture.get("producer") != "real_postgresql_profile_test"
                or capture.get("production_authority") is not False
                or type(capture.get("model_calls_executed")) is not int
                or capture.get("model_calls_executed") != 0
                or capture.get("operations") != list(operations) or capture.get("case") != case
                or json.dumps(capture.get("rendering_identity"), sort_keys=True)
                != json.dumps(identity, sort_keys=True)):
            raise ValueError("scripted capture differs from actual installed identity")
        requests, native = capture.get("requests"), capture.get("native_inputs")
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
                                              declarations=DECLARATIONS, codec=codec,
                                              rendering=identity)
            worker = json.dumps({"snapshot": str(snapshot.resolve()), **native_input,
                                 "max_new_tokens": request.settings.max_output_tokens}).encode()
            tokens = count(native_input)
            if (type(tokens) is not int or not 1 <= tokens <= _local_tool_worker.MAX_INPUT_TOKENS
                    or len(worker) > _local_tool_worker.MAX_REQUEST_BYTES):
                raise ValueError("token or worker-byte limit exceeded; no truncation")
            sizes.append({"original_chars": request.input_size(),
                          "native_chars": len(json.dumps(native_input, ensure_ascii=False)),
                          "admitted_chars": admitted_chars, "worker_bytes": len(worker),
                          "input_tokens": tokens})
        rows.append({"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "requests": sizes})
    return {"scope": "same-runtime scripted PostgreSQL tokenizer sizing only",
            "model_calls": 0, "model_loaded": False, "production_authority": False,
            "rendering_identity": identity, "rows": rows,
            "input_token_cap": _local_tool_worker.MAX_INPUT_TOKENS,
            "output_token_cap": _local_tool_worker.MAX_OUTPUT_TOKENS,
            "output_sizing": "Not a prediction of model output; worker enforces output cap. Prior scripted payload sizing is separate evidence."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        _local_tool_worker.check_snapshot(args.snapshot)
        config = document(strict_json_loads((args.snapshot / "config.json").read_bytes()))
        maximum = config.get("max_position_embeddings")
        if (type(maximum) is not int
                or _local_tool_worker.MAX_INPUT_TOKENS + _local_tool_worker.MAX_OUTPUT_TOKENS > maximum):
            raise ValueError("selected sequence exceeds pinned architecture context")
        sdk = importlib.import_module("transformers")
        tokenizer = sdk.AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True,
                                                      trust_remote_code=False, token=False)

        def count(native: dict[str, JsonValue]) -> int:
            tokens = tokenizer.apply_chat_template(native["messages"], tools=native["tools"],
                add_generation_prompt=True, tokenize=True, return_dict=False)
            if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                raise ValueError("tokenizer did not return actual token IDs")
            return len(tokens)

        write_new(args.report, measure(args.directory, args.snapshot, count))
    except Exception as exc:  # noqa: BLE001 - Dependency errors can carry paths/credentials.
        print(json.dumps({"status": "failed", "exception_kind": type(exc).__name__, "model_calls": 0}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
