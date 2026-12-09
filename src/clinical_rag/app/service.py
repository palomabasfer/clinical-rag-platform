"""Everything the web app computes. No HTTP here, so it can be tested directly.

The engine loads lazily on first use. The cross-encoder cache is switched off so that the
latencies shown in the app are the real cost of reranking, not a cache hit.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..config import Config
from ..pipeline import EvidencePipeline

STAGES = [
    {"id": "bm25", "name": "BM25", "about": "Lexical: matches the words of the query."},
    {"id": "dense", "name": "Dense", "about": "Bi-encoder embeddings, exact cosine search."},
    {"id": "hybrid", "name": "Hybrid (RRF)", "about": "BM25 and dense merged by rank fusion."},
    {
        "id": "rerank",
        "name": "Hybrid + rerank",
        "about": "A cross-encoder re-reads the top results.",
    },
]


class AppError(ValueError):
    """A problem with the request itself (shown to the user as a message)."""


def snippet(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


class AppService:
    def __init__(self, config: Config, root: Path, factory=None):
        """`factory(config)` returns (engine, corpus, relevance, query_vectors); tests inject it."""
        self.config, self.root = config, Path(root)
        self._factory = factory
        self._lock = threading.Lock()
        self._ready = False

    def results(self) -> dict:
        path = self.root / self.config.results_dir / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def _load(self) -> None:
        with self._lock:
            if self._ready:
                return
            factory = self._factory
            if factory is None:
                from ..runtime import build_engine

                def factory(config):
                    return build_engine(config)

            config = self.config
            config = type(config)(
                **{**asdict(config), "data_dir": str(self.root / config.data_dir)}
            )
            engine, corpus, relevance, vectors = factory(config)
            engine.cache = None  # real latencies
            self.engine, self.corpus, self.relevance = engine, corpus, relevance
            self.query_vectors = vectors
            self.pipeline = EvidencePipeline(
                engine, corpus.titles, corpus.texts, self.config.main_depth
            )
            self._ready = True

    # ---------------------------------------------------------------- endpoints

    def status(self) -> dict:
        self._load()
        return {
            "documents": len(self.corpus),
            "queries": len(self.corpus.queries),
            "models": list(self.engine.dense),
            "reranker": self.config.reranker,
            "depth": self.config.main_depth,
        }

    def examples(self, limit: int = 40) -> list[dict]:
        self._load()
        return [
            {"id": i, "text": self.corpus.queries[i], "relevant": len(self.relevance[i])}
            for i in range(min(limit, len(self.corpus.queries)))
            if self.relevance[i]
        ]

    def _hit(self, index: int, score: float, relevant: dict | None) -> dict:
        grade = None if relevant is None else relevant.get(int(index), 0)
        return {
            "id": int(index),
            "title": self.corpus.titles[index],
            "snippet": snippet(self.corpus.texts[index]),
            "score": float(score),
            "grade": grade,
        }

    def search(self, text: str, k: int = 10, example: int | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise AppError("Write a question or some keywords first.")
        self._load()
        k = int(np.clip(k, 1, 30))
        engine, model = self.engine, list(self.engine.dense)[-1]
        known = example is not None and 0 <= example < len(self.corpus.queries)
        known = known and self.corpus.queries[example] == text
        relevant = self.relevance[example] if known else None
        vector = self.query_vectors[model][example] if known else None
        lexical = engine.lexical(text)
        dense = engine.semantic(model, text, vector)
        fused = engine.fuse("hybrid", [lexical, dense])
        reranked = engine.rerank("rerank", text, fused, self.config.main_depth)
        runs = {}
        for key, stage in (
            ("bm25", lexical),
            ("dense", dense),
            ("hybrid", fused),
            ("rerank", reranked),
        ):
            runs[key] = {
                "milliseconds": stage.milliseconds,
                "results": [
                    self._hit(i, s, relevant) for i, s in zip(stage.ids[:k], stage.scores[:k])
                ],
            }
        return {
            "query": text,
            "example": example if known else None,
            "relevant_total": None if relevant is None else len(relevant),
            "k": k,
            "depth": self.config.main_depth,
            "runs": runs,
        }

    def ask(self, question: str, k: int = 5) -> dict:
        question = (question or "").strip()
        if not question:
            raise AppError("Write a question first.")
        self._load()
        answer = self.pipeline.ask(question, int(np.clip(k, 1, 8)))
        return {
            "question": answer.question,
            "extract": answer.extract,
            "milliseconds": answer.milliseconds,
            "stages": answer.stages,
            "passages": [
                {
                    "document": p.document,
                    "doc_id": p.doc_id,
                    "title": p.title,
                    "text": p.text,
                    "score": p.score,
                    "bm25_rank": p.bm25_rank,
                    "dense_rank": p.dense_rank,
                    "sentences": [asdict(s) for s in p.sentences],
                }
                for p in answer.passages
            ],
        }

    def document(self, index: int) -> dict:
        self._load()
        if not 0 <= index < len(self.corpus):
            raise AppError("No such document.")
        return {"id": index, "title": self.corpus.titles[index], "text": self.corpus.texts[index]}
