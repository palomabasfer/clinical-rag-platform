from src.retrieval.hybrid_search import HybridRetriever

def test_hybrid_retriever():
    hybrid = HybridRetriever(dense_weight=0.7, sparse_weight=0.3)
    docs = [
        {'chunk_id': 'c1', 'text': 'Clinical trial for novel monoclonal antibody in oncology.'},
        {'chunk_id': 'c2', 'text': 'Cardiology heart failure treatment guidelines.'}
    ]
    hybrid.index_documents(docs)
    res = hybrid.search('oncology antibody', top_k=2)
    assert len(res) <= 2
    assert 'hybrid_score' in res[0]
