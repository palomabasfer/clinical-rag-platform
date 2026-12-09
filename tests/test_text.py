import numpy as np

from clinical_rag.retrieval import reciprocal_rank_fusion
from clinical_rag.text import BM25Index, chunk_document, tokenize


def test_tokenizer_drops_stop_words_and_plurals():
    assert tokenize("The cells of the studies") == ["cell", "study"]


def test_bm25_ranks_the_matching_document_first():
    texts = ["insulin regulates glucose", "graph indexes speed up search", "glucose and insulin"]
    bm25 = BM25Index()
    bm25.add(texts)
    ids, scores = bm25.search(["graph search", "insulin glucose"], 3)
    assert ids[0, 0] == 1 and set(ids[1, :2]) == {0, 2} and np.all(scores >= 0)


def test_chunks_respect_the_limit_and_keep_offsets():
    text = " ".join(f"Sentence number {i} talks about topic {i % 3}." for i in range(30))
    chunks = chunk_document(text, document=7, max_words=30, overlap_words=8)
    assert len(chunks) > 3
    for chunk in chunks:
        assert len(chunk.text.split()) <= 30 and text[chunk.start : chunk.end] == chunk.text


def test_reciprocal_rank_fusion_rewards_agreement():
    ids, scores = reciprocal_rank_fusion(
        [np.array([[10, 11, 12, 13]]), np.array([[12, 10, 99, 98]])], 3, rrf_k=60
    )
    assert ids[0].tolist() == [10, 12, 11]
    assert scores[0, 0] == 1 / 61 + 1 / 62
