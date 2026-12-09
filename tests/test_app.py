import pytest

pytest.importorskip("fastapi")
from conftest import HashEmbedder, overlap_scorer  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from clinical_rag.app.server import create_app  # noqa: E402
from clinical_rag.data import TOPICS, topic_corpus  # noqa: E402
from clinical_rag.engine import Engine  # noqa: E402


class Corpus:
    def __init__(self, texts):
        self.texts = texts
        self.titles = [f"Paper {i}" for i in range(len(texts))]
        self.queries = list(TOPICS)

    def __len__(self):
        return len(self.texts)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    (root / "configs" / "benchmark.yaml").write_text("main_depth: 10\ndepth: 30\n")
    texts, topic = topic_corpus(per_topic=10)
    embedder = HashEmbedder()

    def factory(config):
        engine = Engine(
            [f"d{i}" for i in range(len(texts))],
            texts,
            {"hash": embedder},
            {"hash": embedder.encode_documents(texts)},
            overlap_scorer,
            None,
            config.depth,
            config.rrf_k,
        )
        relevance = [{int(i): 1 for i in range(len(topic)) if topic[i] == t} for t in range(4)]
        vectors = {"hash": embedder.encode_queries(list(TOPICS))}
        return engine, Corpus(texts), relevance, vectors

    return TestClient(create_app(root, factory=factory))


def test_static_pages_are_served_without_caching(client):
    page = client.get("/")
    assert page.status_code == 200 and "ClinicalLens" in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert client.get("/core.js").status_code == 200


def test_meta_status_and_examples(client):
    assert [s["id"] for s in client.get("/api/meta").json()["stages"]][-1] == "rerank"
    assert client.get("/api/status").json()["documents"] == 40
    assert len(client.get("/api/examples").json()["items"]) == 4


def test_search_runs_every_stage_and_marks_relevance(client):
    body = {"query": TOPICS[1], "k": 5, "example": 1}
    data = client.post("/api/search", json=body).json()
    assert set(data["runs"]) == {"bm25", "dense", "hybrid", "rerank"}
    assert data["relevant_total"] == 10
    for run in data["runs"].values():
        assert len(run["results"]) == 5 and all(h["grade"] == 1 for h in run["results"])


def test_free_text_has_no_ground_truth(client):
    data = client.post("/api/search", json={"query": "protein folding residue", "k": 3}).json()
    assert data["relevant_total"] is None
    assert all(h["grade"] is None for h in data["runs"]["dense"]["results"])


def test_empty_query_is_a_clear_error(client):
    response = client.post("/api/search", json={"query": " ", "k": 3})
    assert response.status_code == 400 and "Write a question" in response.json()["detail"]


def test_ask_returns_cited_verbatim_evidence(client):
    data = client.post("/api/ask", json={"question": TOPICS[2], "k": 3}).json()
    assert len(data["passages"]) == 3 and "[1]" in data["extract"]
    chosen = [s["text"] for p in data["passages"] for s in p["sentences"] if s["chosen"]]
    assert chosen and all(any(c in p["text"] for p in data["passages"]) for c in chosen)


def test_document_lookup(client):
    assert client.get("/api/document/3").json()["title"] == "Paper 3"
    assert client.get("/api/document/9999").status_code == 400
