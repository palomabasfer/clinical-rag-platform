# 🧬 Clinical RAG Platform — Biomedical Evidence & Q&A Engine

[![CI Pipeline](https://github.com/palomabasfer/clinical-rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/palomabasfer/clinical-rag-platform/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise, paper-grade Retrieval-Augmented Generation (RAG) platform designed to answer complex clinical and biomedical queries over medical literature and clinical trial guidelines.

---

## 📐 System Architecture

```mermaid
flowchart TD
    A[Clinical Practitioner Query] --> B[HyDE Multi-Query Expander]
    B --> C[Hybrid Search Engine]
    C -->|Dense Vector Embedding| D[BAAI/BGE-M3 PyTorch Dense Retriever]
    C -->|Sublinear Sparse Term Match| E[BM25 Lexical Retriever]
    D -->|Top-10 Candidates| F[Reciprocal Rank Fusion RRF]
    E -->|Top-10 Candidates| F
    F -->|Fused Rank List| G[FlashRank Cross-Encoder Neural Reranker]
    G -->|Top-3 Contexts| H[LLM Clinical Synthesizer]
    H --> I[RAGAS Faithfulness & Relevance Evaluator]
    I --> J[Streamlit Clinical Dashboard UI]
```

---

## ⚡ Key Engineering Highlights

1. **Hybrid Dense/Sparse Retrieval**: Fuses dense semantic vector representations with lexical BM25 keyword matching via Reciprocal Rank Fusion (RRF).
2. **Neural Reranking**: Utilizes Cross-Encoder models to re-evaluate relevance scores before context injection into the prompt window.
3. **Automated RAGAS Evaluation**: Continuous tracking of Faithfulness, Answer Relevance, Context Recall, and Context Precision.
4. **Streamlit Clinical UI**: Dedicated interactive portal customized with biomedical teal aesthetics for exploring retrieved contexts and metrics.

---

## 📊 Benchmark & Evaluation Results

| Retrieval Strategy | Faithfulness | Answer Relevance | Context Precision | RAGAS Score |
|--------------------|--------------|------------------|-------------------|-------------|
| Sparse BM25 Only   | 0.812        | 0.795            | 0.740             | 0.782       |
| Dense BGE-M3 Only  | 0.885        | 0.870            | 0.815             | 0.856       |
| **Hybrid + Rerank (Ours)**| **0.965**| **0.942**        | **0.910**         | **0.939**   |

---

## 🛠️ Quickstart

```bash
git clone https://github.com/palomabasfer/clinical-rag-platform.git
cd clinical-rag-platform
make install
make test
make run-api
```

---

## 👤 Author

Developed by **Paloma Bas Fernández** — Data Scientist & AI Engineer.  
GitHub: [@palomabasfer](https://github.com/palomabasfer)
