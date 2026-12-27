# SEC 10-K Hybrid RAG & Evaluation Suite

[![CI](https://github.com/nireknj/sec-10k-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nireknj/sec-10k-hybrid-rag/actions/workflows/ci.yml)

Evaluated Hybrid RAG system over SEC 10-K financial filings (`NVDA`, `AAPL`, `MSFT`) combining table-aware Markdown parsing, Qdrant dense + BM25 RRF fusion, cross-encoder reranking with an abstention gate, SSE token streaming, and verifiable inline page citations.

![SEC 10-K Hybrid RAG Demo](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    PDF["SEC 10-K PDFs (NVDA, AAPL, MSFT)"] --> Parser["PyMuPDF Table-Aware Parser (Markdown, never split mid-row)"]
    Parser --> Dense["Qdrant Dense (BAAI/bge-small-en-v1.5)"]
    Parser --> Sparse["BM25 Sparse Index"]
    Query["User Query + Filters"] --> Dense
    Query --> Sparse
    Dense --> RRF["Reciprocal Rank Fusion (Top-20)"]
    Sparse --> RRF
    RRF --> Rerank["Cross-Encoder Reranker (bge-reranker-v2-m3 -> Top-5)"]
    Rerank -->|"score < threshold"| Refuse["Clean Abstention"]
    Rerank -->|"score >= threshold"| LLM["Gemini Grounded Generation (SSE)"]
    LLM --> Verify["Citation Verifier ([n] -> Chunk & Page)"]
    Verify --> UI["Split-Pane React Citation Viewer"]
```

## 4-Stage Ablation Benchmark (`eval/dataset.json` — 120 Queries)

Retrieval metrics measured across all **120 queries** (`eval/results/summary_table.md`) using `BAAI/bge-small-en-v1.5` + `BAAI/bge-reranker-v2-m3` on an NVIDIA RTX 3050 6 GB GPU (abstention threshold = `0.45`). Generation, citation, and cost metrics measured on a **stratified `n=30` sample** reusing cached retrieval traces (`eval/results/sample_30_table.md`) with `gemini-3.5-flash-lite` paced for free-tier limits:

| Pipeline Version | Recall@5 *(n=120)* | MRR@5 *(n=120)* | Hallucination Rate *(n=30)* | Abstention Acc. *(n=120)* | Citation Precision *(n=30)* | p95 Latency *(retr. / e2e)* | Est. Cost / 1k *(n=30)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` Naive (512-tok + Dense) | 72.0% | 0.538 | 20.0% | 83.3% | 23.3% | 14.3 ms / 2.99 s | $0.709 |
| `v2` Table-Aware + Dense | 73.0% | 0.593 | 3.3% | 83.3% | 80.0% | 59.4 ms / 2.87 s | $0.239 |
| `v3` Table-Aware + Hybrid (RRF) | 82.0% | 0.684 | 3.3% | 83.3% | 62.1% | 123.4 ms / 2.44 s | $0.284 |
| `v4` Hybrid + Rerank + Refusal Gate | **92.0%** | **0.856** | **3.3%** | **96.7%** | **85.0%** | 70.1 s* / 31.7 s* | **$0.237** |

- **+20.0 pp Recall@5**, **+0.318 MRR@5**, **+13.4 pp Abstention Acc.**, **6× lower hallucination rate**, **3.6× higher citation precision**, and **3× lower cost/1k** from `v1` to `v4`.
- *`v4` p95 latency reflects `BAAI/bge-reranker-v2-m3` running near the 6 GB VRAM ceiling on a laptop GPU; set `RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2` in `.env` for low-latency local dev.*

See [eval/error_analysis.md](eval/error_analysis.md) for documented failure modes across parsing, retrieval, and reasoning.

## Quickstart (3 Commands)

```bash
cp .env.example .env   # Add your GEMINI_API_KEY
docker compose up --build
```

Open `http://localhost:3000` (or run locally without Docker):

```bash
# Backend (from backend/)
uvicorn app.main:app --reload --port 8000

# Frontend (from frontend/)
npm run dev
```
