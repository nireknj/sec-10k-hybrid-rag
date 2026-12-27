# Product

## Name
SEC 10-K Research Terminal

## What it does
Evaluated Hybrid RAG system over SEC Form 10-K filings for NVIDIA (`NVDA`), Apple (`AAPL`), and Microsoft (`MSFT`) covering FY2025 and FY2026 (including comparative FY2024 income statement columns). Combines table-aware Markdown parsing (never splitting mid-row), Qdrant dense retrieval (`BAAI/bge-small-en-v1.5`), BM25 sparse search, Reciprocal Rank Fusion, cross-encoder reranking (`BAAI/bge-reranker-v2-m3`) with a calibrated abstention gate (`0.45`), Gemini SSE streaming, and inline verifiable page citations.

## Audience & scene
Technical hiring managers, ML engineers, and financial analysts reviewing the repo or querying filings during research. They inspect both live grounded answers with source tables and the 4-stage ablation benchmark (`v1` through `v4`).

## Surface jobs
1. **Workspace:** Ask or replay a query, watch SSE streaming with reranker confidence telemetry, click inline `[n]` citation badges, and inspect the exact extracted Markdown table and `chunk_id` metadata.
2. **Benchmark:** Compare `v1` (Naive Dense), `v2` (Table-Aware Dense), `v3` (Hybrid RRF), and `v4` (Hybrid + Rerank + Refusal Gate) across measured metrics.

## Grounded facts (never invent beyond these)
- Indexed filings: NVDA, AAPL, MSFT 10-K PDFs (FY2025, FY2026).
- Benchmark dataset: 120 queries (40 direct lookup, 35 table numerical, 25 multi-hop, 20 unanswerable).
- Measured `v1 -> v4` retrieval (`n=120`): Recall@5 `72.0% -> 92.0%`, MRR@5 `0.538 -> 0.856`, Abstention Acc. `83.3% -> 96.7%`.
- Measured `v1 -> v4` generation/judge (`n=30` stratified sample): Hallucination Rate `20.0% -> 3.3%`, Citation Precision `23.3% -> 85.0%`, Est. Cost/1k `$0.709 -> $0.237`.
- Interactive Demo mode replays 4 recorded `v4` evaluation traces (`q041`, `q081`, `q001`, `q104`) with zero backend required; Live API mode hits `/api/query/stream`.
