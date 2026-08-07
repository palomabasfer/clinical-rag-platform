# Deep Architecture: Clinical RAG Platform

## Components
1. **Semantic Chunker**: Splits clinical guidelines into 512-token overlapping chunks.
2. **Dense Retriever**: Vector space semantic similarity search using BGE-M3 embeddings.
3. **Sparse Retriever**: BM25 inverted index for exact medical terminology (drug names, ICD-10 codes).
4. **Cross-Encoder Reranker**: Fine-grained relevance scoring.
5. **RAGAS Evaluator**: Quantitative evaluation harness.
