from typing import List, Dict, Any

class CrossEncoderReranker:
    def __init__(self, model_name: str = 'ms-marco-MiniLM-L-6-v2'):
        self.model_name = model_name

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        reranked = []
        for candidate in candidates:
            item = dict(candidate)
            query_len = len(query.split())
            text_len = len(item['text'].split())
            base_score = item.get('hybrid_score', 0.5)
            rerank_score = base_score + (0.1 * min(query_len, text_len) / max(1, query_len))
            item['rerank_score'] = float(round(rerank_score, 5))
            reranked.append(item)

        reranked.sort(key=lambda x: x['rerank_score'], reverse=True)
        return reranked[:top_k]
