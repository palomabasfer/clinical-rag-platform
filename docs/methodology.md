# Methodology

What is measured, so that every number in the README can be reproduced and challenged.

## Data

NFCorpus (BEIR version): 3,633 abstracts and the 323 test queries that have judgements. Queries are NutritionFacts.org video titles and questions. A document is relevant with grade 2 when the video cites it directly and grade 1 when it is linked through an article the video cites. On average a query has dozens of relevant abstracts, many of which only share a topic with it. nDCG uses these grades.

## Pipelines

| Stage | Implementation |
|---|---|
| BM25 | Okapi BM25 (Lucene idf, k1 1.2, b 0.75) over lower-cased, stop-word-filtered, lightly stemmed tokens; written in NumPy/SciPy |
| Dense | `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` (with BGE's query instruction), cosine, exact search over L2-normalised vectors, max 256 tokens |
| Hybrid | reciprocal rank fusion, `rrf_k = 60`, of BM25 and the dense model(s) |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring the first 20, 50 or 100 candidates; the tail keeps its first-stage order |
| Answer | the same cross-encoder scores each sentence (at least 4 words) of the top 3 abstracts; the best 2 per abstract are quoted in their original order, tagged `[n]` |

Because the documents are few (3.6k), dense search is exact; approximate indexes would add nothing here (see the sibling project for HNSW and IVF).

## Metrics and statistics

nDCG@10 (linear gain, graded), MRR@10, Recall@10, Recall@100 and Precision@3 (the share of the three abstracts an answer cites that are relevant). Intervals are 95% percentile bootstrap intervals over **queries** (2,000 draws). Comparisons use a **paired** bootstrap on per-query nDCG; p-values are adjusted with Benjamini–Hochberg across the comparisons listed in `benchmark.comparisons`.

## Latency

Single-query times, p50 and p95 over a subset of queries, on one laptop CPU (Intel, 8 GB, no GPU). The reranker is timed without its cache, since the cache exists only to make the experiment resumable.

## Reproducibility

Settings live in `configs/benchmark.yaml`; unknown keys are rejected. Results are JSON files stamped with a fingerprint of the settings, so a finished experiment is skipped on rerun and recomputed when the settings change. Embeddings and cross-encoder scores are cached on disk with a key (model, texts, order), so changing a model or the data invalidates them. The README results block is rewritten by `make report` between `RESULTS:START/END` markers; no number is typed by hand.

## What this does not establish

* One corpus. NFCorpus is a narrow domain (nutrition and health) with sparse, link-derived labels; method rankings may differ on clinical notes, guidelines or other biomedical corpora.
* The cross-encoder was trained on web search (MS MARCO). A biomedical reranker could behave differently, and none was tried.
* Answer quality is not scored. Quoted sentences are verbatim by construction, which rules out fabrication but not irrelevance; Precision@3 on documents is only a proxy.
* No language model, so no claim is made about generated answers or about RAGAS-style faithfulness metrics.
* Timings are indicative: one machine, background load not controlled.
