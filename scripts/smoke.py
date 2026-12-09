"""Whole pipeline on a toy corpus with stand-in models: no downloads, no PyTorch."""

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from conftest import HashEmbedder, overlap_scorer  # noqa: E402

from clinical_rag.benchmark import run_all  # noqa: E402
from clinical_rag.config import load_config  # noqa: E402
from clinical_rag.data import TOPICS, topic_corpus  # noqa: E402
from clinical_rag.engine import Engine  # noqa: E402
from clinical_rag.evaluation import relevance_by_index  # noqa: E402
from clinical_rag.report import build_report  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config("configs/smoke.yaml")
    texts, topic = topic_corpus(per_topic=15)
    embedder = HashEmbedder()
    ids = [f"d{i}" for i in range(len(texts))]
    engine = Engine(
        ids,
        texts,
        {"hash": embedder},
        {"hash": embedder.encode_documents(texts)},
        overlap_scorer,
        None,
        config.depth,
        config.rrf_k,
    )
    qrels = {f"q{t}": {f"d{i}": 1 for i in np.flatnonzero(topic == t)} for t in range(4)}
    relevance = relevance_by_index(qrels, list(qrels), ids)
    vectors = {"hash": embedder.encode_queries(list(TOPICS))}
    run_all(config, engine, list(TOPICS), relevance, vectors, force=True)
    build_report(config, readme=None)
    print("smoke run complete")
