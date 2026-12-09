from clinical_rag.data import TOPICS
from clinical_rag.pipeline import EvidencePipeline


def pipeline(toy):
    engine, texts, _ = toy
    return EvidencePipeline(engine, [f"Paper {i}" for i in range(len(texts))], texts, depth=20)


def test_answer_cites_relevant_abstracts(toy):
    answer = pipeline(toy).ask(TOPICS[2], k=4)
    _, _, topic = toy
    assert len(answer.passages) == 4
    assert all(topic[p.document] == 2 for p in answer.passages)
    assert "[1]" in answer.extract and set(answer.stages) == {"bm25", "dense", "fusion", "rerank"}


def test_every_quoted_sentence_is_verbatim_from_its_source(toy):
    answer = pipeline(toy).ask(TOPICS[0], k=3)
    chosen = [(i, s) for i, p in enumerate(answer.passages, 1) for s in p.sentences if s.chosen]
    assert chosen
    for number, sentence in chosen:
        assert sentence.text in answer.passages[number - 1].text
        assert f"{sentence.text} [{number}]" in answer.extract


def test_passages_report_where_each_retriever_ranked_them(toy):
    for passage in pipeline(toy).ask(TOPICS[1], k=3).passages:
        assert passage.bm25_rank is None or passage.bm25_rank >= 1
        assert passage.dense_rank is None or passage.dense_rank >= 1
