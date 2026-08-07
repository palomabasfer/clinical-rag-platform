from src.indexer.prompt_templates import CLINICAL_PROMPT_TEMPLATE

def test_prompt():
    assert "{context}" in CLINICAL_PROMPT_TEMPLATE
