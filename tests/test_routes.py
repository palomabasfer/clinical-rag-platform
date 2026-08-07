from fastapi.testclient import TestClient
from src.api.routes import app

client = TestClient(app)

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"

def test_query_route():
    resp = client.post("/rag/query", json={"query": "diabetes treatment", "top_k": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert "evaluation_metrics" in data
