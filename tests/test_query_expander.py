from src.retrieval.query_expander import HyDEQueryExpander

def test_query_expansion():
    expander = HyDEQueryExpander()
    queries = expander.expand_query("diabetes")
    assert len(queries) == 3
