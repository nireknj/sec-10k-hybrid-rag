<div align="center">

# SEC 10-K Hybrid RAG & Evaluation Suite

**Verifiable financial Q&A over SEC Form 10-K filings (`NVDA`, `AAPL`, `MSFT`) with table-aware parsing, hybrid RRF retrieval, cross-encoder reranking, abstention gating, and a 4-stage ablation benchmark.**

[![CI](https://github.com/nireknj/sec-10k-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/nireknj/sec-10k-hybrid-rag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1c3a8a)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-0f5c5e)
![React + Vite](https://img.shields.io/badge/frontend-React%20%2B%20Vite-9e4712)
![Qdrant](https://img.shields.io/badge/vectors-Qdrant-c9341d)

<br />

<img src="docs/demo-v2.gif" alt="SEC 10-K Research Terminal — Workspace, Benchmark, and Filings views" width="900" />

</div>

---

## Highlights

| Metric (`v1 → v4`) | Baseline (`v1`) | Final (`v4`) | Improvement |
|---|---:|---:|---:|
| **Recall@5** *(n=120)* | 72.0% | **92.0%** | **+20.0 pp** |
| **MRR@5** *(n=120)* | 0.538 | **0.856** | **+0.318 (+59%)** |
| **Abstention Accuracy** *(n=120)* | 83.3% | **96.7%** | **+13.4 pp** |
| **Hallucination Rate** *(n=30)* | 20.0% | **3.3%** | **6× lower** |
| **Citation Precision** *(n=30)* | 23.3% | **85.0%** | **3.6× higher** |
| **Est. Cost / 1k Queries** *(n=30)* | $0.709 | **$0.237** | **3× cheaper** |

- **Zero-setup Interactive Demo:** Open the React frontend immediately without Docker, Qdrant, or an API key to replay 4 recorded `v4` evaluation traces (`Table Numerical`, `Multi-Hop`, `Direct Lookup`, and `Refusal Gate`).
- **Verifiable Inline Citations:** Every `[n]` badge maps to an exact chunk ID, filing year, Item section, page number, and extracted Markdown table.
- **Refusal Gate:** Queries scoring below the calibrated `0.45` cross-encoder threshold skip LLM generation cleanly to prevent fabrication.
- **Acetate Tabbed Reference Manual UI:** Full-hue section boards (`Workspace` Ultramarine, `Benchmark` Forest-Teal, `Filings` Oxide-Ochre) with a stepped fore-edge tab rail and `Literata` / `Archivo` / `Chivo Mono` typography. See [DESIGN.md](DESIGN.md).

## Screenshots

| Workspace (Query & Citations) | Benchmark (v1–v4 Ablation) | Filings (Indexed Corpus) |
|---|---|---|
| <img src="docs/workspace.png" alt="Workspace view" /> | <img src="docs/benchmark.png" alt="Benchmark view" /> | <img src="docs/filings.png" alt="Filings view" /> |

## Architecture

```mermaid
flowchart LR
    PDF["SEC 10-K PDFs<br/>(NVDA, AAPL, MSFT)"] --> Parser["PyMuPDF Table-Aware Parser<br/>(Markdown, never split mid-row)"]
    Parser --> Dense["Qdrant Dense<br/>(BAAI/bge-small-en-v1.5)"]
    Parser --> Sparse["BM25 Sparse Index"]
    Query["User Query + Filters"] --> Dense
    Query --> Sparse
    Dense --> RRF["Reciprocal Rank Fusion<br/>(Top-20)"]
    Sparse --> RRF
    RRF --> Rerank["Cross-Encoder Reranker<br/>(bge-reranker-v2-m3 → Top-5)"]
    Rerank -->|"score < 0.45"| Refuse["Clean Abstention"]
    Rerank -->|"score ≥ 0.45"| LLM["Gemini Grounded Generation<br/>(SSE Streaming)"]
    LLM --> Verify["Citation Verifier<br/>([n] → Chunk & Page)"]
    Verify --> UI["Split-Pane Citation Viewer"]
```

## 4-Stage Ablation Benchmark

Retrieval and abstention metrics cover all **120 queries** (`eval/dataset.json`: 40 direct lookup, 35 table numerical, 25 multi-hop, 20 unanswerable). Generation, citation precision, and cost metrics were evaluated on a **stratified `n=30` sample** reusing cached retrieval traces under Gemini free-tier rate limits (15 RPM).

| Pipeline Version | Recall@5 *(n=120)* | MRR@5 *(n=120)* | Hallucination Rate *(n=30)* | Abstention Acc. *(n=120)* | Citation Precision *(n=30)* | p95 Latency *(retr. / e2e)* | Est. Cost / 1k *(n=30)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1` Naive (512-tok + Dense) | 72.0% | 0.538 | 20.0% | 83.3% | 23.3% | 14.3 ms / 2.99 s | $0.709 |
| `v2` Table-Aware + Dense | 73.0% | 0.593 | 3.3% | 83.3% | 80.0% | 59.4 ms / 2.87 s | $0.239 |
| `v3` Table-Aware + Hybrid (RRF) | 82.0% | 0.684 | 3.3% | 83.3% | 62.1% | 123.4 ms / 2.44 s | $0.284 |
| `v4` Hybrid + Rerank + Refusal Gate | **92.0%** | **0.856** | **3.3%** | **96.7%** | **85.0%** | 70.1 s\* / 31.7 s\* | **$0.237** |

<sub>\* `v4` p95 latency was measured with `BAAI/bge-reranker-v2-m3` running near a 6 GB laptop GPU VRAM ceiling. Set `RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2` in `.env` for low-latency CPU or local dev use. Raw artifacts: [eval/results/summary_table.md](eval/results/summary_table.md) and [eval/results/sample_30_table.md](eval/results/sample_30_table.md).</sub>

See **[eval/error_analysis.md](eval/error_analysis.md)** for per-bucket breakdowns, the post-benchmark `fiscal_year` fallback fix (`table_numerical` Recall@5: `80.0% → 88.6%`), and remaining failure modes.

## Quickstart

### Option 1 — Interactive Demo (No Backend / No API Key)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The app defaults to **Interactive Demo** mode with recorded real `v4` traces and the full **Benchmark** and **Filings** tabs.

### Option 2 — Full Stack with Docker Compose

```bash
cp .env.example .env   # Add your GEMINI_API_KEY
docker compose up --build
```

Open `http://localhost:3000` (API on `http://localhost:8000`).

### Option 3 — Local Dev (Backend + Frontend)

```bash
# Backend (from backend/)
uvicorn app.main:app --reload --port 8000

# Frontend (from frontend/)
npm run dev
```

Then switch the header toggle from **Interactive Demo** to **Live API**.

## Reproduce the Benchmark

```bash
# 1. Run full 120-query retrieval ablation and cache traces locally
python eval/run_benchmark.py --skip-generation --no-calibrate

# 2. Run paced Gemini generation + LLM-as-a-judge reusing cached traces
python eval/run_benchmark.py --reuse-traces --no-calibrate \
  --sample-limit 30 --min-api-interval 4.2 --output-prefix sample_30
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Liveness check and active model / reranker / threshold config |
| `GET` | `/api/filings` | Indexed SEC 10-K filings from `data/filings/manifest.json` |
| `POST` | `/api/query` | Synchronous RAG response with verified citations & telemetry |
| `POST` | `/api/query/stream` | SSE stream emitting `metadata`, `token`, `citations`, and `done` events |

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── ingestion/       # PyMuPDF table-aware parser, naive chunker, Qdrant indexer
│   │   ├── retrieval/       # Qdrant dense store, BM25 sparse index, RRF, cross-encoder reranker
│   │   ├── generation/      # Gemini client (tenacity retries), prompts, citation verifier
│   │   ├── pipeline.py      # Unified v1–v4 pipeline with auto-year fallback & SSE hooks
│   │   └── main.py          # FastAPI endpoints
│   └── tests/               # pytest unit & API tests
├── frontend/
│   └── src/
│       ├── components/      # AnswerPane, SourcePane, MarkdownTable, BenchmarkView, FilingsView
│       └── data/            # Real exported demo cases & benchmark summary rows
├── eval/
│   ├── dataset.json         # 120-query stratified SEC 10-K benchmark
│   ├── run_benchmark.py     # Ablation runner with trace caching & API pacing
│   ├── judge.py             # LLM-as-a-judge faithfulness evaluator
│   └── error_analysis.md    # Measured failure modes & per-bucket breakdown
├── docs/                    # demo.gif and section screenshots
├── .github/workflows/ci.yml # ruff, mypy, pytest, and frontend build CI
├── docker-compose.yml
├── DESIGN.md
└── PRODUCT.md
```

## Checks & CI

Every push and PR runs [.github/workflows/ci.yml](.github/workflows/ci.yml):
- **Backend:** `ruff check .`, `mypy app` (`strict = true`), `pytest` (13 passing)
- **Frontend:** `npm ci && npm run build` (`tsc -b && vite build`)

## Known Limitations

- PyMuPDF `find_tables()` occasionally splits wrapped multi-line row labels (e.g., `"Research and development"` → `"Resear" | "ch"`), documented in [eval/error_analysis.md](eval/error_analysis.md).
- Near-domain unanswerable questions (e.g., OpenAI cash dividends paid to Microsoft) can score high on cross-encoder overlap (`0.924`) and rely on the LLM grounding prompt for refusal.
- Raw SEC 10-K PDFs, local Qdrant storage, and trace caches are intentionally gitignored.
