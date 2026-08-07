import math
from typing import List, Dict, Any

class BM25SparseRetriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: List[Dict[str, Any]] = []
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0

    def index_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.corpus = documents
        self.doc_len = [len(doc['text'].lower().split()) for doc in documents]
        self.avg_doc_len = sum(self.doc_len) / float(len(self.doc_len)) if self.doc_len else 1.0

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_terms = query.lower().split()
        scores = []

        for idx, doc in enumerate(self.corpus):
            text_terms = doc['text'].lower().split()
            score = 0.0
            for term in query_terms:
                freq = text_terms.count(term)
                if freq > 0:
                    idf = math.log((len(self.corpus) + 1.0) / (1.0 + 1.0))
                    denom = freq + self.k1 * (1 - self.b + self.b * (self.doc_len[idx] / self.avg_doc_len))
                    score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append((score, doc))

        scores.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, doc in scores[:top_k]:
            item = dict(doc)
            item['sparse_score'] = float(score)
            results.append(item)
        return results
