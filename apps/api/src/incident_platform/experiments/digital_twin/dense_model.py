"""A pinned, hash-checked MiniLM encoder on ONNX Runtime CPU; no fallback model."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from importlib import import_module
from pathlib import Path
from typing import Protocol, TypedDict, cast
from urllib.request import Request, urlopen

import numpy as np
from numpy.typing import NDArray

from .context_data import JsonObject

type Float32Array = NDArray[np.float32]


# The pinned ONNX/tokenizer packages do not publish typing markers. These
# interfaces describe the methods used here without changing either library.
class _RuntimeSettings(Protocol):
    intra_op_num_threads: int
    inter_op_num_threads: int


class _RuntimeInput(Protocol):
    name: str


class _RuntimeSession(Protocol):
    def get_inputs(self) -> list[_RuntimeInput]: ...

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, NDArray[np.int64]]
    ) -> list[Float32Array]: ...


class _TokenEncoding(Protocol):
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class _Tokenizer(Protocol):
    def enable_truncation(self, max_length: int) -> None: ...

    def encode_batch(self, inputs: list[str]) -> list[_TokenEncoding]: ...


class ModelFile(TypedDict):
    remote: str
    bytes: int
    sha256: str


class Encoder(Protocol):
    def encode(self, texts: list[str], *, batch_size: int = 16) -> Float32Array: ...

    def stats(self) -> JsonObject: ...


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES: dict[str, ModelFile] = {
    "model.onnx": {
        "remote": "onnx/model.onnx",
        "bytes": 90405214,
        "sha256": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    },
    "tokenizer.json": {
        "remote": "tokenizer.json",
        "bytes": 466247,
        "sha256": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
}
POOLING = "attention-mask mean pooling, then L2 normalization"
MAX_TOKENS = 256
EMBEDDING_DIMENSION = 384
CACHE_VERSION = MODEL_REVISION + ":onnx-fp32:mean-l2:256:v1"
_ENCODERS: dict[str, MiniLMEncoder] = {}
_ENCODERS_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_manifest() -> JsonObject:
    return {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "license_metadata": "apache-2.0",
        "files": MODEL_FILES,
        "pooling": POOLING,
        "max_tokens": MAX_TOKENS,
        "dimension": EMBEDDING_DIMENSION,
        "provider": "CPUExecutionProvider",
        "model_card": f"https://huggingface.co/{MODEL_ID}/blob/{MODEL_REVISION}/README.md",
    }


def ensure_model(cache_dir: Path, *, download: bool = False) -> Path:
    destination = Path(cache_dir) / "embedding_model"
    destination.mkdir(parents=True, exist_ok=True)
    for name, spec in MODEL_FILES.items():
        path = destination / name
        if path.exists():
            if path.stat().st_size != spec["bytes"] or _sha256(path) != spec["sha256"]:
                raise ValueError(
                    f"Cached embedding asset {name} failed its pinned hash; remove that asset and run prepare again."
                )
            continue
        if not download:
            raise ValueError(
                "The pinned dense encoder is not prepared. Run the prepare command first; no lexical-only fallback is allowed."
            )
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{spec['remote']}"
        partial = path.with_suffix(path.suffix + ".download")
        try:
            request = Request(url, headers={"User-Agent": "SIMS-DT-research-benchmark/1.0"})
            with urlopen(request, timeout=45) as response, partial.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if partial.stat().st_size != spec["bytes"] or _sha256(partial) != spec["sha256"]:
                raise ValueError(
                    f"Downloaded embedding asset {name} does not match the pinned size/hash."
                )
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    manifest = destination / "MODEL_MANIFEST.json"
    manifest.write_text(
        json.dumps(model_manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


class MiniLMEncoder:
    """Cache exact text vectors, not per-case indexes or future observations."""

    def __init__(self, cache_dir: Path, *, download: bool = False) -> None:
        runtime = import_module("onnxruntime")
        tokenizers = import_module("tokenizers")
        model_dir = ensure_model(cache_dir, download=download)
        settings = cast(_RuntimeSettings, runtime.SessionOptions())
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = cast(
            _RuntimeSession,
            runtime.InferenceSession(
                str(model_dir / "model.onnx"),
                sess_options=settings,
                providers=["CPUExecutionProvider"],
            ),
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = cast(
            _Tokenizer, tokenizers.Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        )
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.cache_path = Path(cache_dir) / "dense_vectors.sqlite3"
        self.cache_lock = threading.Lock()
        self.encoded_texts = 0
        self.cached_texts = 0
        with sqlite3.connect(self.cache_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vectors (model TEXT, text_sha256 TEXT, dimension INTEGER, vector BLOB, PRIMARY KEY(model,text_sha256))"
            )

    def encode(self, texts: list[str], *, batch_size: int = 16) -> Float32Array:
        if not texts:
            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        keys = [hashlib.sha256(value.encode("utf-8")).hexdigest() for value in texts]
        unique = dict(zip(keys, texts))
        vectors: dict[str, Float32Array] = {}
        # The runner is sequential by default; this also protects cache writes if imported elsewhere.
        with self.cache_lock, sqlite3.connect(self.cache_path, timeout=30) as connection:
            for start in range(0, len(unique), 400):
                subset = list(unique)[start : start + 400]
                placeholders = ",".join("?" for _ in subset)
                for key, dimension, blob in connection.execute(
                    f"SELECT text_sha256,dimension,vector FROM vectors WHERE model=? AND text_sha256 IN ({placeholders})",
                    [CACHE_VERSION, *subset],
                ):
                    array = np.frombuffer(blob, dtype="<f4")
                    if (
                        dimension != EMBEDDING_DIMENSION
                        or array.size != EMBEDDING_DIMENSION
                        or not np.isfinite(array).all()
                    ):
                        raise ValueError(
                            "The dense-vector cache contains an invalid vector; recreate the cache."
                        )
                    vectors[key] = array
            self.cached_texts += sum(key in vectors for key in keys)
            missing = [key for key in unique if key not in vectors]
            for start in range(0, len(missing), batch_size):
                batch_keys = missing[start : start + batch_size]
                encoded = self._infer([unique[key] for key in batch_keys])
                for key, vector in zip(batch_keys, encoded):
                    vectors[key] = vector
                    connection.execute(
                        "INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
                        (CACHE_VERSION, key, EMBEDDING_DIMENSION, vector.astype("<f4").tobytes()),
                    )
                connection.commit()
                self.encoded_texts += len(batch_keys)
        return np.stack([vectors[key] for key in keys]).astype(np.float32)

    def _infer(self, texts: list[str]) -> Float32Array:
        batch = self.tokenizer.encode_batch(texts)
        length = max(len(encoded.ids) for encoded in batch)
        shape = (len(batch), length)
        inputs = {
            "input_ids": np.zeros(shape, dtype=np.int64),
            "attention_mask": np.zeros(shape, dtype=np.int64),
            "token_type_ids": np.zeros(shape, dtype=np.int64),
        }
        for row, encoded in enumerate(batch):
            size = len(encoded.ids)
            inputs["input_ids"][row, :size] = encoded.ids
            inputs["attention_mask"][row, :size] = encoded.attention_mask
            inputs["token_type_ids"][row, :size] = encoded.type_ids
        outputs = self.session.run(
            None, {key: value for key, value in inputs.items() if key in self.inputs}
        )
        token_embeddings = outputs[0]
        if token_embeddings.ndim != 3 or token_embeddings.shape[-1] != EMBEDDING_DIMENSION:
            raise ValueError("The pinned ONNX encoder returned an unexpected tensor shape.")
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        pooled = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return cast(
            Float32Array,
            (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(
                np.float32
            ),
        )

    def stats(self) -> JsonObject:
        return {
            "encoded_texts": self.encoded_texts,
            "cached_texts": self.cached_texts,
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "dimension": EMBEDDING_DIMENSION,
        }


def get_encoder(cache_dir: Path, *, download: bool = False) -> MiniLMEncoder:
    key = str(Path(cache_dir).resolve())
    with _ENCODERS_LOCK:
        if key not in _ENCODERS:
            _ENCODERS[key] = MiniLMEncoder(Path(cache_dir), download=download)
        return _ENCODERS[key]
