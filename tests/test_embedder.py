from src.retrieval.pytorch_dense_embedder import PyTorchDenseEmbedder

def test_embedder():
    emb = PyTorchDenseEmbedder()
    vecs = emb.encode(["medical text"])
    assert vecs.shape == (1, 1024)
