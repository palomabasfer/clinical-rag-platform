import math
import numpy as np
from typing import List, Dict, Any

class SublinearTFBM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def compute_idf(self, doc_freq: int, total_docs: int) -> float:
        return math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
