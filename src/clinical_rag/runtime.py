"""Build the real engine from data on disk. Needs the `neural` extra (PyTorch)."""

from __future__ import annotations

from pathlib import Path

from .config import Config
from .data import NFCorpus, load_nfcorpus
from .engine import Engine
from .evaluation import relevance_by_index
from .text.embedders import (
    CrossEncoderReranker,
    PairScoreCache,
    SentenceTransformerEmbedder,
    cached_encode,
)


def build_engine(config: Config, with_reranker: bool = True):
    """Returns (engine, corpus, relevance, query_vectors). Missing embeddings are computed."""
    root = Path(config.data_dir)
    corpus: NFCorpus = load_nfcorpus(root / "raw")
    texts = [corpus.document(i) for i in range(len(corpus))]
    embedders, vectors, query_vectors = {}, {}, {}
    for name, spec in config.dense_models.items():
        embedder = SentenceTransformerEmbedder(
            spec["model"], spec.get("query_prefix", ""), config.max_tokens
        )
        embedders[name] = embedder
        vectors[name] = cached_encode(embedder, texts, root / "embeddings" / f"docs_{name}.npy")
        query_vectors[name] = cached_encode(
            embedder, corpus.queries, root / "embeddings" / f"queries_{name}.npy", queries=True
        )
    scorer = cache = None
    if with_reranker:
        reranker = CrossEncoderReranker(config.reranker, config.max_tokens)
        scorer = reranker.score
        cache = PairScoreCache(root / "cache" / "pair_scores.json", config.reranker)
    engine = Engine(
        corpus.ids, texts, embedders, vectors, scorer, cache, config.depth, config.rrf_k
    )
    relevance = relevance_by_index(corpus.qrels, corpus.query_ids, corpus.ids)
    return engine, corpus, relevance, query_vectors
