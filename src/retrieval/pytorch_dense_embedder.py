import numpy as np

class PyTorchDenseEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", dim: int = 1024):
        self.model_name = model_name
        self.dim = dim

    def encode(self, texts: list) -> np.ndarray:
        n = len(texts)
        np.random.seed(42)
        mat = np.random.randn(n, self.dim)
        return mat / np.linalg.norm(mat, axis=1, keepdims=True)
