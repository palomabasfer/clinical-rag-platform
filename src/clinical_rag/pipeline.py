"""Evidence-cited answers without a language model.

A question goes through BM25, a dense model, reciprocal rank fusion and a cross-encoder
reranker. The answer is then *extractive*: the cross-encoder also scores every sentence of the
top abstracts, and the best ones are quoted, each tagged with the abstract it came from. Every
sentence in an answer is a verbatim substring of a retrieved abstract (the tests check it), so
the answer cannot assert anything the evidence does not say, though it can still be off topic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .engine import Engine, Stage

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class SentenceScore:
    text: str
    score: float
    chosen: bool = False


@dataclass
class Passage:
    document: int
    doc_id: str
    title: str
    text: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    sentences: list[SentenceScore] = field(default_factory=list)


@dataclass
class Answer:
    question: str
    extract: str
    passages: list[Passage]
    milliseconds: float
    stages: dict[str, float]


def _rank_of(stage: Stage, document: int) -> int | None:
    found = np.flatnonzero(stage.ids == document)
    return int(found[0]) + 1 if len(found) else None


class EvidencePipeline:
    def __init__(self, engine: Engine, titles: list[str], texts: list[str], depth: int = 50):
        self.engine, self.titles, self.texts, self.depth = engine, titles, texts, depth

    def ask(self, question: str, k: int = 5, cited: int = 3, per_document: int = 2) -> Answer:
        import time

        engine = self.engine
        start = time.perf_counter()
        model = list(engine.dense)[-1]
        lexical = engine.lexical(question)
        dense = engine.semantic(model, question)
        fused = engine.fuse("hybrid", [lexical, dense])
        reranked = engine.rerank("rerank", question, fused, self.depth)
        passages = []
        for position, document in enumerate(reranked.ids[:k]):
            document = int(document)
            passages.append(
                Passage(
                    document,
                    engine.doc_ids[document],
                    self.titles[document],
                    self.texts[document],
                    float(reranked.scores[position]),
                    _rank_of(lexical, document),
                    _rank_of(dense, document),
                )
            )
        pieces = []
        for number, passage in enumerate(passages[:cited], start=1):
            sentences = [s.strip() for s in _SENTENCE.split(passage.text) if len(s.split()) >= 4]
            if not sentences:
                continue
            scores = engine.scorer([(question, s) for s in sentences])
            passage.sentences = [SentenceScore(s, float(v)) for s, v in zip(sentences, scores)]
            best = sorted(np.argsort(-scores)[:per_document])  # keep the abstract's own order
            for index in best:
                passage.sentences[int(index)].chosen = True
                pieces.append(f"{sentences[int(index)]} [{number}]")
        return Answer(
            question,
            " ".join(pieces),
            passages,
            (time.perf_counter() - start) * 1000,
            {
                "bm25": lexical.milliseconds,
                "dense": dense.milliseconds,
                "fusion": fused.milliseconds,
                "rerank": reranked.milliseconds,
            },
        )
