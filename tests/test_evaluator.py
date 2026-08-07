from src.evaluation.ragas_evaluator import RagasEvaluator

def test_ragas_evaluator():
    evaluator = RagasEvaluator()
    res = evaluator.evaluate('query', ['ctx1'], 'answer')
    assert 'faithfulness' in res
    assert 'ragas_score' in res
    assert res['ragas_score'] > 0.0
