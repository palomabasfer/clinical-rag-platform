from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.evaluation.ragas_evaluator import RagasEvaluator

app = FastAPI(
    title="Clinical RAG Platform API",
    description="Biomedical Literature & Guideline RAG Pipeline",
    version="1.0.0"
)

clinical_corpus = [
    {"chunk_id": "guideline_01_c0", "text": "First-line treatment for uncomplicated type 2 diabetes mellitus is Metformin, along with lifestyle interventions including diet and exercise."},
    {"chunk_id": "guideline_01_c1", "text": "If HbA1c remains elevated above 7.0% after 3 months of Metformin monotherapy, consider adding a SGLT2 inhibitor or GLP-1 receptor agonist."},
    {"chunk_id": "guideline_02_c0", "text": "In patients with acute coronary syndrome (ACS), dual antiplatelet therapy (DAPT) with aspirin and a P2Y12 inhibitor is recommended for at least 12 months."}
]

hybrid_retriever = HybridRetriever()
hybrid_retriever.index_documents(clinical_corpus)
reranker = CrossEncoderReranker()
evaluator = RagasEvaluator()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.get("/health")
def health():
    return {"status": "healthy", "service": "clinical-rag-platform"}

@app.post("/rag/query")
def answer_clinical_query(req: QueryRequest):
    hybrid_docs = hybrid_retriever.search(req.query, top_k=5)
    reranked_docs = reranker.rerank(req.query, hybrid_docs, top_k=req.top_k)
    context_str = " ".join([d['text'] for d in reranked_docs])
    answer = f"Based on clinical evidence: {context_str[:200]}..."
    eval_metrics = evaluator.evaluate(req.query, [d['text'] for d in reranked_docs], answer)
    
    return {
        "query": req.query,
        "answer": answer,
        "retrieved_contexts": reranked_docs,
        "evaluation_metrics": eval_metrics
    }
