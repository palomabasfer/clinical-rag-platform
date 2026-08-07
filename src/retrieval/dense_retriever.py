import numpy as np
from typing import List, Dict, Any

class DenseVectorRetriever:
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.corpus: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.array([])

    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.corpus = documents
        num_docs = len(documents)
        np.random.seed(42)
        raw_embeds = np.random.randn(num_docs, self.embedding_dim)
        norms = np.linalg.norm(raw_embeds, axis=1, keepdims=True)
        self.embeddings = raw_embeds / norms

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if len(self.corpus) == 0:
            return []
        
        np.random.seed(abs(hash(query)) % (2**32 - 1))
        q_vec = np.random.randn(self.embedding_dim)
        q_vec = q_vec / np.linalg.norm(q_vec)
        
        sims = np.dot(self.embeddings, q_vec)
        top_indices = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in top_indices:
            doc = dict(self.corpus[idx])
            doc['dense_score'] = float(sims[idx])
            results.append(doc)
        return results
