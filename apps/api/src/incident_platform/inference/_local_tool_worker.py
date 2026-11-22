"""Private optional subprocess entrypoint. Standard-library import path until execution.

This is not a server or general user-controlled Python runner. SDK access is dynamic
so ordinary application/CI imports never require torch or transformers.
"""

import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any  # Optional SDK tensor/tokenizer APIs are isolated behind this worker.

MODEL_FILES = {
    "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "README.md": "2e1bcd8bd964728a820be709fa0f7b9dd54817a94fd2254c535df70c5e67fada",
    "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
RUNTIME = {
    "torch": "2.14.1+cpu",
    "transformers": "5.20.2",
    "huggingface_hub": "2.3.0",
    "safetensors": "0.8.0",
    "tokenizers": "0.23.3",
    "jinja2": "3.1.6",
}
MAX_REQUEST_BYTES = 524288
PROFILE_VERSION = "qwen15b-cpu-bf16-tools-r1"
MAX_INPUT_TOKENS = 24576
MAX_OUTPUT_TOKENS = 1536


def check_snapshot(snapshot: Path) -> None:
    # Explicit allowlist also prevents a later tokenizer template/adapter file from
    # silently overriding the pinned files. HF snapshot symlinks are allowed.
    if {p.name for p in snapshot.iterdir()} != set(MODEL_FILES):
        raise ValueError("snapshot file set differs")
    for name, digest in MODEL_FILES.items():
        with (snapshot / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("snapshot bytes differ")


def execute(document: dict[str, Any]) -> dict[str, object]:
    if platform.python_version() != "3.12.14":
        raise ValueError("optional Python version differs")
    if {key: importlib.metadata.version(key) for key in RUNTIME} != RUNTIME:
        raise ValueError("optional runtime versions differ")
    snapshot = Path(document["snapshot"])
    check_snapshot(snapshot)
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
    )
    inputs = tokenizer.apply_chat_template(
        document["messages"],
        tools=document["tools"],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    count = int(inputs["input_ids"].shape[-1])
    maximum = document["max_new_tokens"]
    if not 1 <= count <= MAX_INPUT_TOKENS or type(maximum) is not int or not 1 <= maximum <= MAX_OUTPUT_TOKENS:
        raise ValueError("token budget exceeded; input is never truncated")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
    ).eval()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=maximum,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            num_beams=1,
            use_cache=True,
        )
    elapsed = round((time.perf_counter() - start) * 1000)
    new = output[0, count:]
    tokens = int(new.shape[-1])
    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    finished = tokens > 0 and int(new[-1]) in eos_ids
    # Decode only generated tokens, with no fence stripping, JSON repair or trimming.
    text = tokenizer.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {
        "completion": text,
        "input_tokens": count,
        "output_tokens": tokens,
        "generation_ms": elapsed,
        "finish_reason": "eos" if finished else "length",
        "profile_version": PROFILE_VERSION,
    }


def main() -> None:
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("worker request too large")
    result = execute(json.loads(raw))
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
