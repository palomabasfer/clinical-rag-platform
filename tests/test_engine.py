import numpy as np
from conftest import HashEmbedder

from clinical_rag.benchmark import is_done, run_all, run_retrieval
from clinical_rag.config import Config, load_config
from clinical_rag.data import TOPICS
from clinical_rag.evaluation import relevance_by_index


def labelled(texts, topic):
    qrels = {f"q{t}": {f"d{i}": 1 for i in np.flatnonzero(topic == t)} for t in range(4)}
    ids = [f"d{i}" for i in range(len(texts))]
    return relevance_by_index(qrels, list(qrels), ids)


def test_each_stage_returns_ranked_documents(toy):
    engine, _, topic = toy
    query = TOPICS[1]
    lexical = engine.lexical(query)
    dense = engine.semantic("hash", query)
    fused = engine.fuse("hybrid", [lexical, dense])
    for stage in (lexical, dense, fused):
        assert len(stage.ids) == 30 and stage.milliseconds >= 0
        assert topic[stage.ids[0]] == 1
    assert len(set(fused.ids.tolist())) == 30


def test_rerank_only_reorders_the_head(toy):
    engine, _, _ = toy
    first = engine.lexical(TOPICS[0])
    reranked = engine.rerank("r", TOPICS[0], first, depth=10)
    assert sorted(reranked.ids[:10]) == sorted(first.ids[:10])
    np.testing.assert_array_equal(reranked.ids[10:], first.ids[10:])
    assert np.all(np.diff(reranked.scores[:10]) <= 1e-9)


def test_pair_scores_are_cached(toy):
    engine, _, _ = toy
    calls = []
    inner = engine.scorer
    engine.scorer = lambda pairs: (calls.append(len(pairs)), inner(pairs))[1]
    candidates = engine.lexical(TOPICS[2]).ids[:5]
    first = engine.pair_scores(TOPICS[2], candidates)
    second = engine.pair_scores(TOPICS[2], candidates)
    np.testing.assert_array_equal(first, second)
    assert calls == [5]


def test_retrieval_experiment_reports_every_stage_and_paired_tests(toy):
    engine, texts, topic = toy
    config = Config(rerank_depths=(10, 20), main_depth=20, depth=30, n_bootstrap=100)
    relevance = labelled(texts, topic)
    vectors = {"hash": HashEmbedder().encode_queries(list(TOPICS))}
    result = run_retrieval(config, engine, list(TOPICS), relevance, vectors)
    names = set(result["summary"])
    assert {"bm25", "hash", "hybrid_hash", "rerank_hybrid_hash_d20", "rerank_bm25_d10"} <= names
    assert result["summary"]["bm25"]["ndcg"]["mean"] > 0.8
    assert all(0 <= r["p_adjusted"] <= 1 for r in result["paired"])
    assert all(len(v["ndcg"]) == 4 for v in result["per_query"].values())


def test_unknown_config_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("top_kk: 3\n")
    try:
        load_config(path)
    except ValueError as error:
        assert "top_kk" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_run_all_is_resumable_and_fingerprinted(toy, tmp_path):
    import dataclasses

    engine, texts, topic = toy
    config = dataclasses.replace(
        Config(rerank_depths=(10,), main_depth=10, depth=30, n_bootstrap=50, latency_queries=2),
        results_dir=str(tmp_path / "out"),
    )
    vectors = {"hash": HashEmbedder().encode_queries(list(TOPICS))}
    run_all(config, engine, list(TOPICS), labelled(texts, topic), vectors)
    assert {p.stem for p in (tmp_path / "out").glob("*.json")} == {"retrieval", "latency"}
    stamp = (tmp_path / "out" / "retrieval.json").stat().st_mtime_ns
    run_all(config, engine, list(TOPICS), labelled(texts, topic), vectors)
    assert (tmp_path / "out" / "retrieval.json").stat().st_mtime_ns == stamp
    assert not is_done(dataclasses.replace(config, rrf_k=10), "retrieval")
