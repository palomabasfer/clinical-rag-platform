from src.retrieval.reranker import CrossEncoderReranker

def test_reranker():
    reranker = CrossEncoderReranker()
    candidates = [
        {'chunk_id': 'c1', 'text': 'Short text', 'hybrid_score': 0.6},
        {'chunk_id': 'c2', 'text': 'Longer clinical text with details', 'hybrid_score': 0.8}
    ]
    reranked = reranker.rerank('clinical query', candidates, top_k=1)
    assert len(reranked) == 1
    assert reranked[0]['chunk_id'] == 'c2'
