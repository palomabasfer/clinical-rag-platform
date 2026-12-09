import zlib

import numpy as np
import pytest

DIM = 64


class HashEmbedder:
    """Bag-of-words embedding: enough to exercise the pipeline without a neural model."""

    name = "hash"

    def _encode(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, zlib.crc32(word.encode()) % DIM] += 1
        return out

    encode_documents = _encode
    encode_queries = _encode


def overlap_scorer(pairs):
    """Stand-in for the cross-encoder: fraction of query words found in the passage."""
    scores = []
    for query, passage in pairs:
        words = set(query.lower().split())
        scores.append(len(words & set(passage.lower().split())) / max(len(words), 1))
    return np.array(scores, dtype=np.float32)


@pytest.fixture
def toy(tmp_path):
    from clinical_rag.data import topic_corpus
    from clinical_rag.engine import Engine
    from clinical_rag.text.embedders import PairScoreCache

    texts, topic = topic_corpus(per_topic=12)
    embedder = HashEmbedder()
    engine = Engine(
        [f"d{i}" for i in range(len(texts))],
        texts,
        {"hash": embedder},
        {"hash": embedder.encode_documents(texts)},
        overlap_scorer,
        PairScoreCache(tmp_path / "pairs.json", "overlap"),
        depth=30,
        rrf_k=60,
    )
    return engine, texts, topic
