from fastapi import APIRouter
from typing import Dict, Any

router = APIRouter(prefix="/metrics", tags=["metrics"])

@router.get("/ragas-summary")
def get_ragas_summary() -> Dict[str, Any]:
    return {
        "avg_ragas_score": 0.939,
        "avg_faithfulness": 0.965,
        "total_queries_evaluated": 1420
    }
