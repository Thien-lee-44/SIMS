"""Hybrid retrieval over public entity documents: MiniLM, BM25, and exact IDs."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, OrderedDict
from pathlib import Path
from time import perf_counter, process_time
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .context_data import ContextBase, JsonObject, document_rows, text
from .dense_model import CACHE_VERSION, Encoder, Float32Array, get_encoder, model_manifest

_INDEX_CACHE: OrderedDict[str, HybridIndex] = OrderedDict()


def _terms(value: str) -> list[str]:
    """Keep the exact ID as a token and also index its component words."""
    tokens = re.findall(r"[\w]+(?:[-.:][\w]+)*", value.casefold())
    return tokens + [
        part
        for token in tokens
        if re.search(r"[-.:]", token)
        for part in re.split(r"[-.:]", token)
        if part
    ]


class HybridIndex:
    def __init__(self, documents: list[JsonObject], encoder: Encoder) -> None:
        self.documents = documents
        self.vectors = encoder.encode([text(doc["text"]) for doc in documents])
        counts = [Counter(_terms(text(doc["text"]))) for doc in documents]
        self.lengths = np.asarray([sum(count.values()) for count in counts], dtype=float)
        self.average_length = max(float(self.lengths.mean()), 1.0)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, count in enumerate(counts):
            for token, frequency in count.items():
                self.postings.setdefault(token, []).append((i, frequency))
        n = len(documents)
        self.idf = {
            token: math.log(1 + (n - len(rows) + 0.5) / (len(rows) + 0.5))
            for token, rows in self.postings.items()
        }
        self.entity_casefold: dict[str, str] = {}
        for doc in documents:
            for identity in cast(list[str], doc["visible_entity_ids"]):
                self.entity_casefold[identity.casefold()] = identity

    def rank(
        self, query: str, query_vector: Float32Array
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], Float32Array, NDArray[np.float64]]:
        size = len(self.documents)
        lexical = np.zeros(size)
        for token in set(_terms(query)):
            for i, frequency in self.postings.get(token, []):
                length_adjustment = frequency + 1.2 * (
                    1 - 0.75 + 0.75 * self.lengths[i] / self.average_length
                )
                lexical[i] += self.idf[token] * frequency * 2.2 / length_adjustment
        dense = self.vectors @ query_vector
        exact_ids = {
            self.entity_casefold[token] for token in _terms(query) if token in self.entity_casefold
        }
        exact = np.asarray(
            [
                2
                if text(doc["document_id"])[7:] in exact_ids
                else 1
                if exact_ids.intersection(cast(list[str], doc["visible_entity_ids"]))
                else 0
                for doc in self.documents
            ],
            dtype=float,
        )
        fusion = np.zeros(size)
        # Constants and weights stay fixed during evaluation; equal scores keep input order.
        for scores, weight, positive_only in (
            (lexical, 1.0, True),
            (dense, 1.0, False),
            (exact, 1.0, True),
        ):
            order = np.argsort(-scores, kind="stable")
            rank = 0
            for index in order:
                if positive_only and scores[index] <= 0:
                    continue
                rank += 1
                fusion[index] += weight / (60 + rank)
        return fusion, lexical, dense, exact


class RAGContext(ContextBase):
    def __init__(
        self,
        building: JsonObject,
        case: JsonObject,
        cache_dir: Path,
        options: JsonObject | None = None,
    ) -> None:
        super().__init__(building, case, options)
        self.encoder = get_encoder(cache_dir)
        documents = document_rows(self.building)
        fingerprint = hashlib.sha256(
            (
                CACHE_VERSION + ":" + ":".join(text(doc["content_sha256"]) for doc in documents)
            ).encode()
        ).hexdigest()
        self.index_cache_hit = fingerprint in _INDEX_CACHE
        if self.index_cache_hit:
            self.index = _INDEX_CACHE.pop(fingerprint)
        else:
            self.index = HybridIndex(documents, self.encoder)
        _INDEX_CACHE[fingerprint] = self.index
        while len(_INDEX_CACHE) > 8:
            _INDEX_CACHE.popitem(last=False)
        self.index_fingerprint = fingerprint
        self.setup_seconds = perf_counter() - self.started
        self.setup_cpu_seconds = process_time() - self.started_cpu
        self.index_measurement_scope = (
            "local hybrid-index construction or cache reuse; encoder/vector-cache state applies"
        )

    def tool_help(self) -> JsonObject:
        return {
            "tool": "lookup",
            "arguments": {
                "query": "an English or identifier-based query over the building's text facts",
                "top_k": "number of complete entity documents, default 12, maximum 64",
                "offset": "zero-based rank offset, default 0; use it to read further pages",
            },
            "examples": [
                {"query": "POINT_ID located_in room"},
                {"query": "UPSTREAM_EQUIPMENT_ID depends_on downstream equipment", "top_k": 12},
                {"query": "ROOM_ID temperature airflow sensors"},
                {"query": "Supply branch east label", "top_k": 12},
            ],
            "retrieval": {
                "dense_model": model_manifest(),
                "lexical": "BM25 k1=1.2, b=0.75",
                "fusion": "Equal-weight reciprocal rank fusion, constant 60, over dense, BM25 and exact-ID rankings",
                "documents": "One entity, its raw attributes, and all incident relations with source references; full text returned, no answer summaries",
            },
            "meaning": "All methods use the same raw facts. Retrieve further entities or pages for multi-hop questions. Reverse depends_on gives downstream equipment; located_in gives room membership. Metadata is returned separately and never embedded. A matching document may contain several possible locations; retrieval does not resolve ambiguity.",
        }

    def lookup(self, arguments: JsonObject, elapsed_seconds: int = 0) -> JsonObject:
        started = perf_counter()
        self.query_count += 1
        try:
            query = text(arguments.get("query", "")).strip()
            if not query or len(query) > 2000:
                raise ValueError("query must contain 1..2,000 characters.")
            top_k = arguments.get("top_k", self.options.get("rag_top_k", 12))
            offset = arguments.get("offset", 0)
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 64:
                raise ValueError("top_k must be an integer from 1 to 64.")
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ValueError("offset must be a nonnegative integer.")
            scores, lexical, dense, exact = self.index.rank(query, self.encoder.encode([query])[0])
            order = np.argsort(-scores, kind="stable")[offset : offset + top_k]
            docs = [
                {
                    **self.index.documents[int(i)],
                    "scores": {
                        "rrf": float(scores[i]),
                        "bm25": float(lexical[i]),
                        "dense_cosine": float(dense[i]),
                        "exact_id": int(exact[i]),
                    },
                }
                for i in order
            ]
            ids = [
                identity for doc in docs for identity in cast(list[str], doc["visible_entity_ids"])
            ]
            refs = [ref for doc in docs for ref in cast(list[str], doc["source_refs"])]
            remaining = offset + top_k < len(self.index.documents)
            return self.result(
                {
                    "documents": docs,
                    "offset": offset,
                    "total_documents": len(self.index.documents),
                    "more_documents_available": remaining,
                },
                ids,
                refs,
                elapsed_seconds,
                partial=remaining,
            )
        finally:
            self.query_seconds += perf_counter() - started

    def stats(self) -> JsonObject:
        return {
            **super().stats(),
            "index_cache_hit": self.index_cache_hit,
            "index_fingerprint": self.index_fingerprint,
            "documents": len(self.index.documents),
            "dense_model": model_manifest(),
            "dense_encoder": self.encoder.stats(),
        }
