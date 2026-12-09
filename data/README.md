# Data

Nothing in this folder is committed except this file. `make data benchmark` regenerates everything.

| Path | What | Source |
|---|---|---|
| `raw/nfcorpus/` | 3,633 nutrition and medical abstracts, 3,237 queries, graded labels | [BEIR NFCorpus](https://github.com/beir-cellar/beir), archive SHA-256 checked (recorded at first download; the publisher gives none) |
| `embeddings/*.npy` | float32 vectors per model, with a `.json` key (model, size, text hash, query flag) | computed locally |
| `cache/pair_scores.json` | cross-encoder scores for every (query, document) pair already scored | computed locally |

NFCorpus (Boteva et al., ECIR 2016) is for research use and is not redistributed here.
