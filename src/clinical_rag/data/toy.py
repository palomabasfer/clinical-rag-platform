"""A tiny labelled text corpus for tests and the smoke run."""

from __future__ import annotations

import numpy as np

TOPICS = (
    "insulin glucose diabetes metabolism",
    "graph neighbour search index",
    "protein folding structure residue",
    "telescope galaxy redshift survey",
)
_FILLER = ("study", "result", "method", "analysis", "data", "model")


def topic_corpus(per_topic: int = 15, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """Tiny labelled text corpus: each document is a bag of words from one topic plus filler."""
    rng = np.random.default_rng(seed)
    texts, topic = [], []
    for index, words in enumerate(TOPICS):
        vocabulary = words.split()
        for _ in range(per_topic):
            body = " ".join(rng.choice(vocabulary, 12)) + " " + " ".join(rng.choice(_FILLER, 6))
            texts.append(body)
            topic.append(index)
    return texts, np.asarray(topic)
