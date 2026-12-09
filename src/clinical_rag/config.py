"""Settings of the benchmark. Strict: unknown keys in the YAML file are errors, not ignored."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def _models() -> dict:
    return {
        "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": ""},
        "bge": {"model": "BAAI/bge-small-en-v1.5", "query_prefix": BGE_PREFIX},
    }


@dataclass(frozen=True)
class Config:
    data_dir: str = "data"
    results_dir: str = "results"
    seed: int = 0

    dense_models: dict = field(default_factory=_models)
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    max_tokens: int = 256

    top_k: int = 10
    depth: int = 100  # candidates each first-stage retriever hands on
    rrf_k: int = 60
    rerank_depths: tuple = (20, 50, 100)
    main_depth: int = 50  # the depth used by the app and quoted in the README
    n_bootstrap: int = 2000
    latency_queries: int = 60

    def fingerprint(self) -> str:
        payload = dataclasses.asdict(self)
        for key in ("data_dir", "results_dir"):
            payload.pop(key)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def load_config(path: str | Path) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {}
    known = {f.name: f for f in dataclasses.fields(Config)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    for key, value in values.items():
        if isinstance(known[key].default, tuple):
            values[key] = tuple(value)
    return Config(**values)
