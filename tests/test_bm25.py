from src.retrieval.bm25_retriever import BM25SparseRetriever

def test_bm25_retriever():
    retriever = BM25SparseRetriever()
    docs = [
        {'chunk_id': 'c1', 'text': 'Diabetes mellitus treatment includes insulin and metformin.'},
        {'chunk_id': 'c2', 'text': 'Hypertension management with ACE inhibitors.'}
    ]
    retriever.index_documents(docs)
    results = retriever.search('diabetes metformin', top_k=1)
    assert len(results) == 1
    assert results[0]['chunk_id'] == 'c1'
