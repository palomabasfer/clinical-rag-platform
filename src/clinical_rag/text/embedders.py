"""Sentence embeddings with an on-disk cache, and the cross-encoder reranker."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """A bi-encoder from the sentence-transformers hub (needs the `neural` extra)."""

    def __init__(self, model: str, query_prefix: str = "", max_tokens: int = 256):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover
            raise ImportError("pip install 'clinical-rag-platform[neural]'") from error
        self.name = model
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model, device="cpu")
        self._model.max_seq_length = max_tokens

    def _encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])  # similar lengths per batch: less padding
        out = self._model.encode(
            [texts[i] for i in order],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result = np.empty_like(out)
        result[order] = out
        return result.astype(np.float32)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])


def cached_encode(
    embedder: Embedder, texts: Sequence[str], cache: str | Path, queries: bool = False
) -> np.ndarray:
    """Encode once, reuse while the model, the texts and their order are unchanged."""
    cache = Path(cache)
    digest = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
    key = {"embedder": embedder.name, "n": len(texts), "texts": digest, "queries": queries}
    meta = cache.with_suffix(".json")
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        return np.load(cache)
    encode = embedder.encode_queries if queries else embedder.encode_documents
    vectors = encode(texts).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    meta.write_text(json.dumps(key))
    return vectors


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly; far more precise than a bi-encoder, far slower."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_tokens: int = 256):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:  # pragma: no cover
            raise ImportError("pip install 'clinical-rag-platform[neural]'") from error
        self.name = model
        self._model = CrossEncoder(model, device="cpu", max_length=max_tokens)

    def score(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(p[1]) for p in pairs])
        scores = self._model.predict(
            [pairs[i] for i in order], batch_size=batch_size, show_progress_bar=False
        )
        out = np.empty(len(pairs), dtype=np.float32)
        out[order] = scores
        return out


class PairScoreCache:
    """Cross-encoder scores memoised on disk, so reranking experiments can be resumed."""

    def __init__(self, path: str | Path, model: str):
        self.path, self.model = Path(path), model
        self.scores: dict[str, float] = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved.get("model") == model:
                self.scores = saved["scores"]

    @staticmethod
    def key(query: str, doc_id: str) -> str:
        return hashlib.sha256(f"{query}\x00{doc_id}".encode()).hexdigest()[:20]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"model": self.model, "scores": self.scores}))
