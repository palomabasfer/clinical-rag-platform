"""The experiments behind the README: retrieval quality by stage, and the cost of each stage."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from .config import Config
from .engine import Engine, Stage
from .evaluation import (
    benjamini_hochberg,
    bootstrap_mean,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
)

logger = logging.getLogger(__name__)

EXPERIMENTS = ("retrieval", "latency")


def _write(config: Config, name: str, payload: dict) -> None:
    out = Path(config.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"fingerprint": config.fingerprint(), **payload}
    (out / f"{name}.json").write_text(json.dumps(payload, indent=1))


def is_done(config: Config, name: str) -> bool:
    path = Path(config.results_dir) / f"{name}.json"
    return path.exists() and json.loads(path.read_text())["fingerprint"] == config.fingerprint()


def first_stages(engine: Engine, config: Config, query: str, vectors: dict) -> dict[str, Stage]:
    """Every first-stage ranking for one query, keyed by name."""
    stages = {"bm25": engine.lexical(query)}
    for model in engine.dense:
        stages[model] = engine.semantic(model, query, vectors.get(model))
    models = list(engine.dense)
    for model in models:
        stages[f"hybrid_{model}"] = engine.fuse(f"hybrid_{model}", [stages["bm25"], stages[model]])
    if len(models) > 1:
        everything = [stages["bm25"], *(stages[m] for m in models)]
        stages["hybrid_all"] = engine.fuse("hybrid_all", everything)
    return stages


def rerank_sources(engine: Engine) -> list[str]:
    """Which first stages get a reranked variant: lexical, best-known dense, and the hybrid."""
    dense = list(engine.dense)[-1:]  # the last configured model is the stronger one
    return ["bm25", *dense, *(f"hybrid_{m}" for m in dense)]


def run_retrieval(
    config: Config,
    engine: Engine,
    queries: list[str],
    relevance: list[dict[int, int]],
    query_vectors: dict[str, np.ndarray],
) -> dict:
    """Rank the corpus for every query with every pipeline and score it against the labels."""
    k, depth = config.top_k, config.depth
    rankings: dict[str, list[np.ndarray]] = {}
    for position, query in enumerate(queries):
        vectors = {m: v[position] for m, v in query_vectors.items()}
        stages = first_stages(engine, config, query, vectors)
        for name, stage in stages.items():
            rankings.setdefault(name, []).append(stage.ids)
        if engine.scorer is not None:
            for source in rerank_sources(engine):
                for d in config.rerank_depths:
                    name = f"rerank_{source}_d{d}"
                    rankings.setdefault(name, []).append(
                        engine.rerank(name, query, stages[source], min(d, depth)).ids
                    )
            if engine.cache is not None and position % 10 == 9:
                engine.cache.save()
                logger.info("%d / %d queries", position + 1, len(queries))
    if engine.cache is not None:
        engine.cache.save()
    ranked = {name: np.stack(rows) for name, rows in rankings.items()}
    per_query = {
        name: {
            "ndcg": ndcg_at_k(r, relevance, k),
            "mrr": mrr_at_k(r, relevance, k),
            "recall": recall_at_k(r, relevance, k),
            "recall_depth": recall_at_k(r, relevance, depth),
            "precision3": precision_at_k(r, relevance, 3),
        }
        for name, r in ranked.items()
    }
    summary = {}
    for name, metrics in per_query.items():
        row = {}
        for metric, values in metrics.items():
            mean, low, high = bootstrap_mean(values, config.n_bootstrap, config.seed)
            row[metric] = {"mean": mean, "low": low, "high": high}
        summary[name] = row

    pairs = comparisons(engine, config)
    paired = []
    for a, b in pairs:
        if a in per_query and b in per_query:
            diff, low, high, p = paired_bootstrap(
                per_query[a]["ndcg"], per_query[b]["ndcg"], config.n_bootstrap, config.seed
            )
            paired.append({"a": a, "b": b, "diff": diff, "low": low, "high": high, "p": p})
    for row, adjusted in zip(paired, benjamini_hochberg([r["p"] for r in paired])):
        row["p_adjusted"] = adjusted
    return {
        "k": k,
        "depth": depth,
        "main_depth": config.main_depth,
        "n_queries": len(queries),
        "n_documents": len(engine.doc_ids),
        "mean_relevant": float(np.mean([len(r) for r in relevance])),
        "models": list(engine.dense),
        "summary": summary,
        "paired": paired,
        "per_query": {n: {m: v.tolist() for m, v in ms.items()} for n, ms in per_query.items()},
    }


def comparisons(engine: Engine, config: Config) -> list[tuple[str, str]]:
    models = list(engine.dense)
    best = models[-1]
    d = config.main_depth
    pairs = [(m, "bm25") for m in models]
    pairs += [(f"hybrid_{m}", "bm25") for m in models]
    pairs += [(f"hybrid_{best}", best)]
    if len(models) > 1:
        pairs += [(best, models[0]), ("hybrid_all", f"hybrid_{best}")]
    pairs += [
        (f"rerank_hybrid_{best}_d{d}", f"hybrid_{best}"),
        (f"rerank_hybrid_{best}_d{d}", "bm25"),
        (f"rerank_bm25_d{d}", "bm25"),
        (f"rerank_{best}_d{d}", best),
    ]
    return pairs


def run_latency(config: Config, engine: Engine, queries: list[str], scorer_cold=None) -> dict:
    """Median and p95 time of each stage on single queries (the way a service is used)."""
    samples: dict[str, list[float]] = {}
    count = min(config.latency_queries, len(queries))
    cold = scorer_cold or engine.scorer
    depth = config.main_depth
    for query in queries[:count]:
        stages = first_stages(engine, config, query, {})
        for name, stage in stages.items():
            samples.setdefault(name, []).append(stage.milliseconds)
        if cold is not None:
            source = rerank_sources(engine)[-1]
            ids = stages[source].ids[:depth]
            start = time.perf_counter()
            cold([(query, engine.doc_texts[i]) for i in ids])  # no cache: the real cost
            samples.setdefault(f"rerank_{depth}", []).append((time.perf_counter() - start) * 1000)
    rows = {
        name: {
            "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)),
            "mean": float(np.mean(v)),
        }
        for name, v in samples.items()
    }
    return {"queries": count, "depth": depth, "stages": rows}


def run_all(
    config: Config,
    engine: Engine,
    queries: list[str],
    relevance: list[dict[int, int]],
    query_vectors: dict[str, np.ndarray],
    only: str | None = None,
    force: bool = False,
    scorer_cold=None,
) -> None:
    for name in EXPERIMENTS:
        if only and name != only:
            continue
        if not force and is_done(config, name):
            logger.info("skip %s (already done)", name)
            continue
        logger.info("=== %s ===", name)
        start = time.perf_counter()
        if name == "retrieval":
            result = run_retrieval(config, engine, queries, relevance, query_vectors)
        else:
            result = run_latency(config, engine, queries, scorer_cold)
        result["minutes"] = round((time.perf_counter() - start) / 60, 1)
        _write(config, name, result)
