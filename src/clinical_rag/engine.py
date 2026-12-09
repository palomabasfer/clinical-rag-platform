"""The retrieval stack for one corpus: BM25, dense indexes, fusion and cross-encoder reranking.

Both the benchmark and the app use it, so what is measured is what is served.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .index import FlatIndex
from .retrieval import reciprocal_rank_fusion
from .text import BM25Index
from .text.embedders import Embedder, PairScoreCache

Scorer = Callable[[Sequence[tuple[str, str]]], np.ndarray]


@dataclass
class Stage:
    """The ranking one stage produced for one query, with its cost."""

    name: str
    ids: np.ndarray
    scores: np.ndarray
    milliseconds: float


@dataclass
class Engine:
    doc_ids: list[str]
    doc_texts: list[str]
    embedders: dict[str, Embedder] = field(default_factory=dict)
    doc_vectors: dict[str, np.ndarray] = field(default_factory=dict)
    scorer: Scorer | None = None
    cache: PairScoreCache | None = None
    depth: int = 100
    rrf_k: int = 60

    def __post_init__(self) -> None:
        self.bm25 = BM25Index()
        self.bm25.add(self.doc_texts)
        self.dense = {}
        for name, vectors in self.doc_vectors.items():
            index = FlatIndex()
            index.add(vectors)
            self.dense[name] = index

    # ------------------------------------------------------------ first stage

    def lexical(self, query: str) -> Stage:
        start = time.perf_counter()
        ids, scores = self.bm25.search([query], self.depth)
        return Stage("bm25", ids[0], scores[0], (time.perf_counter() - start) * 1000)

    def semantic(self, model: str, query: str, vector: np.ndarray | None = None) -> Stage:
        start = time.perf_counter()
        if vector is None:
            vector = self.embedders[model].encode_queries([query])[0]
        found = self.dense[model].search(vector[None], self.depth)
        return Stage(model, found.ids[0], found.similarity[0], (time.perf_counter() - start) * 1000)

    def fuse(self, name: str, stages: Sequence[Stage]) -> Stage:
        start = time.perf_counter()
        ids, scores = reciprocal_rank_fusion([s.ids[None] for s in stages], self.depth, self.rrf_k)
        elapsed = sum(s.milliseconds for s in stages) + (time.perf_counter() - start) * 1000
        return Stage(name, ids[0], scores[0], elapsed)

    # ---------------------------------------------------------------- rerank

    def pair_scores(self, query: str, candidates: np.ndarray) -> np.ndarray:
        """Cross-encoder score of each candidate; cached pairs cost nothing."""
        if self.scorer is None:
            raise RuntimeError("This engine has no reranker.")
        keys = [PairScoreCache.key(query, self.doc_ids[c]) for c in candidates]
        known = self.cache.scores if self.cache is not None else {}
        missing = [i for i, key in enumerate(keys) if key not in known]
        if missing:
            fresh = self.scorer([(query, self.doc_texts[candidates[i]]) for i in missing])
            for i, value in zip(missing, fresh):
                known[keys[i]] = float(value)
        return np.array([known[key] for key in keys], dtype=np.float32)

    def rerank(self, name: str, query: str, first: Stage, depth: int) -> Stage:
        """Reorder the first `depth` candidates by cross-encoder score; the tail is unchanged."""
        start = time.perf_counter()
        head = first.ids[:depth]
        scores = self.pair_scores(query, head)
        order = np.argsort(-scores, kind="stable")
        ids = np.concatenate([head[order], first.ids[depth:]])
        merged = np.concatenate([scores[order], np.full(len(first.ids) - len(head), -np.inf)])
        return Stage(
            name,
            ids,
            merged.astype(np.float32),
            first.milliseconds + (time.perf_counter() - start) * 1000,
        )
