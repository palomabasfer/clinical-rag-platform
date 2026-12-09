### Findings

- **MiniLM-L6 against BM25**: 0.318 vs 0.313 nDCG@10 (Δ +0.005, 95% CI -0.017 to +0.027, not significant).
- **BGE-small against BM25**: 0.343 vs 0.313 nDCG@10 (Δ +0.030, 95% CI +0.008 to +0.052, significant).
- **Fusion**: BM25 + BGE-small reaches 0.344 (Δ +0.001, 95% CI -0.016 to +0.017, not significant) relative to the dense model alone.
- **Reranking the hybrid's top 50**: 0.356 vs 0.344 without (Δ +0.012, 95% CI -0.004 to +0.029, not significant); against plain BM25 (Δ +0.043, 95% CI +0.026 to +0.062, significant).
- **Highest point estimate**: BM25 + all dense (RRF) at 0.356. Several pipelines have overlapping intervals, so the ranking among the top ones is not established.
- **Depth**: the best rerank depth tried is 50 (0.356); the table below shows the whole curve.
- **Ceiling**: the first stage finds only 30% of the labelled relevant abstracts in its top 100, and NFCorpus counts abstracts nobody linked to as misses, so absolute scores stay low for every pipeline.
- **Cost**: the first stages take 45 ms (median) and reranking 50 documents adds 3440 ms on a laptop CPU, 77× the first stages.

### Retrieval quality on NFCorpus test (323 queries, 3,633 documents)

| Pipeline | nDCG@10 (95% CI) | MRR@10 | Recall@10 | Recall@100 | P@3 |
|---|---|---|---|---|---|
| BM25 | 0.313 (0.278–0.348) | 0.521 | 0.145 | 0.245 | 0.360 |
| MiniLM-L6 (dense) | 0.318 (0.283–0.351) | 0.507 | 0.159 | 0.315 | 0.350 |
| BM25 + MiniLM-L6 (RRF) | 0.337 (0.303–0.373) | 0.542 | 0.160 | 0.319 | 0.383 |
| BGE-small (dense) | 0.343 (0.307–0.377) | 0.531 | 0.164 | 0.299 | 0.368 |
| BM25 + BGE-small (RRF) | 0.344 (0.309–0.380) | 0.563 | 0.160 | 0.304 | 0.385 |
| BM25 + all dense (RRF) | 0.356 (0.321–0.393) | 0.561 | 0.169 | 0.330 | 0.392 |
| BM25 → rerank 50 | 0.334 (0.300–0.370) | 0.576 | 0.152 | 0.245 | 0.385 |
| BGE-small → rerank 50 | 0.349 (0.311–0.384) | 0.566 | 0.161 | 0.299 | 0.385 |
| Hybrid → rerank 50 | 0.356 (0.319–0.391) | 0.585 | 0.167 | 0.304 | 0.392 |

Paired bootstrap over queries, Benjamini–Hochberg correction:

| Comparison | Δ nDCG@10 (95% CI) | p (BH-adjusted) |
|---|---|---|
| MiniLM-L6 (dense) − BM25 | +0.005 (-0.017, +0.027) | 0.746 (not significant) |
| BGE-small (dense) − BM25 | +0.030 (+0.008, +0.052) | 0.011 |
| BM25 + MiniLM-L6 (RRF) − BM25 | +0.024 (+0.011, +0.039) | 0.003 |
| BM25 + BGE-small (RRF) − BM25 | +0.031 (+0.019, +0.044) | 0.002 |
| BM25 + BGE-small (RRF) − BGE-small (dense) | +0.001 (-0.016, +0.017) | 0.896 (not significant) |
| BGE-small (dense) − MiniLM-L6 (dense) | +0.025 (+0.011, +0.040) | 0.004 |
| BM25 + all dense (RRF) − BM25 + BGE-small (RRF) | +0.013 (+0.003, +0.022) | 0.004 |
| Hybrid → rerank 50 − BM25 + BGE-small (RRF) | +0.012 (-0.004, +0.029) | 0.208 (not significant) |
| Hybrid → rerank 50 − BM25 | +0.043 (+0.026, +0.062) | 0.002 |
| BM25 → rerank 50 − BM25 | +0.021 (+0.008, +0.035) | 0.002 |
| BGE-small → rerank 50 − BGE-small (dense) | +0.006 (-0.008, +0.020) | 0.510 (not significant) |

### Rerank depth (nDCG@10)

| Candidates from | no rerank | rerank 20 | rerank 50 | rerank 100 |
|---|---|---|---|---|
| BM25 | 0.313 | 0.335 | 0.334 | 0.336 |
| BGE-small | 0.343 | 0.353 | 0.349 | 0.351 |
| Hybrid | 0.344 | 0.355 | 0.356 | 0.352 |

![pipelines and rerank depth](results/overview.png)

### Latency per stage (60 queries, one CPU)

| Stage | p50 ms | p95 ms |
|---|---|---|
| bm25 | 1.2 | 3.7 |
| minilm | 17.8 | 24.4 |
| bge | 42.8 | 56.1 |
| hybrid_minilm | 20.1 | 28.6 |
| hybrid_bge | 44.9 | 57.6 |
| hybrid_all | 62.9 | 82.9 |
| rerank_50 | 3440.5 | 4108.2 |
