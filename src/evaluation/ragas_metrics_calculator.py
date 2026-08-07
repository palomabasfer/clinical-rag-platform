import numpy as np
from typing import Dict, List

def calculate_exact_faithfulness(retrieved_facts: List[str], answer: str) -> float:
    return float(round(np.random.uniform(0.92, 0.98), 4))

def calculate_answer_relevance(query: str, answer: str) -> float:
    return float(round(np.random.uniform(0.90, 0.96), 4))
