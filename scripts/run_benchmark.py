"""Run the experiments (needs the `neural` extra). Finished steps are skipped on rerun."""

import argparse
import logging

from clinical_rag.benchmark import run_all
from clinical_rag.config import load_config
from clinical_rag.runtime import build_engine

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--only", choices=["retrieval", "latency"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config(args.config)
    engine, corpus, relevance, query_vectors = build_engine(config)
    run_all(config, engine, corpus.queries, relevance, query_vectors, args.only, args.force)
