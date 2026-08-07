from typing import List, Dict, Any
from src.retrieval.bm25_retriever import BM25SparseRetriever
from src.retrieval.dense_retriever import DenseVectorRetriever

class HybridRetriever:
    def __init__(self, dense_weight: float = 0.7, sparse_weight: float = 0.3):
        self.dense_retriever = DenseVectorRetriever()
        self.sparse_retriever = BM25SparseRetriever()
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.dense_retriever.index_documents(documents)
        self.sparse_retriever.index_documents(documents)

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> List[Dict[str, Any]]:
        dense_res = self.dense_retriever.search(query, top_k=top_k * 2)
        sparse_res = self.sparse_retriever.search(query, top_k=top_k * 2)

        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}

        for rank, doc in enumerate(dense_res):
            cid = doc['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.dense_weight / (rrf_k + rank + 1)
            doc_map[cid] = doc

        for rank, doc in enumerate(sparse_res):
            cid = doc['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.sparse_weight / (rrf_k + rank + 1)
            doc_map[cid] = doc

        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        final_results = []
        for cid in sorted_cids[:top_k]:
            item = dict(doc_map[cid])
            item['hybrid_score'] = float(round(rrf_scores[cid], 5))
            final_results.append(item)
        return final_results
