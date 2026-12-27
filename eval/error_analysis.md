# Error Analysis — SEC 10-K Hybrid RAG (`v4`)

Measured on `eval/dataset.json` (120 queries) after applying the `fiscal_year` fallback fix using `BAAI/bge-small-en-v1.5` + `BAAI/bge-reranker-v2-m3` with abstention threshold `0.45` (full outputs in [eval/results/benchmark_details.json](results/benchmark_details.json) and stratified `n=30` generation/judge details in [eval/results/sample_30_details.json](results/sample_30_details.json)).

## Per-Bucket Retrieval & Gate Breakdown (`n=120`)

| Bucket | n | `v1` Recall@5 / MRR@5 | `v2` Recall@5 / MRR@5 | `v3` Recall@5 / MRR@5 | `v4` Recall@5 / MRR@5 | `v4` False Abstentions |
|---|---:|---:|---:|---:|---:|---:|
| `direct_lookup` | 40 | 80.0% / 0.692 | 77.5% / 0.717 | 85.0% / 0.772 | **92.5% / 0.912** | 1 (`q025`) |
| `table_numerical` | 35 | 60.0% / 0.407 | 62.9% / 0.496 | 82.9% / 0.667 | **88.6% / 0.814** | 0 |
| `multi_hop` | 25 | 76.0% / 0.475 | 80.0% / 0.530 | 76.0% / 0.567 | **96.0% / 0.824** | 1 (`q090`) |
| `unanswerable` | 20 | 0.0% abst. acc. | 0.0% abst. acc. | 0.0% abst. acc. | **90.0% abst. acc.** | 2 missed (`q105`, `q118`) |

Overall `v4` achieves **92.0% Recall@5** (+20.0 pp vs. `v1`), **0.856 MRR@5** (+0.318 vs. `v1`), and **96.7% abstention accuracy** (116/120 correct gate decisions). On the stratified `n=30` end-to-end sample, `v4` reaches **3.3% hallucination rate** (vs. 20.0% for `v1`), **85.0% citation precision** (vs. 23.3% for `v1`), and **$0.237 / 1k queries** (vs. $0.709 for `v1`).

## Documented Failure Modes (`v4`)

### 1. Fixed: Metadata Filter Over-Pruning (Recovered `q043`, `q046`, `q058`)
- In the baseline run, `q043`, `q046`, and `q058` (*"FY2024 revenue / gross margin / net sales"*) returned **0 hits** because `extract_query_filters()` applied a hard `MatchValue(2024)` filter when only FY2025/FY2026 filings were indexed.
- Adding the automatic fallback in [pipeline.py](../backend/app/pipeline.py) recovered all 3 comparative-table queries, lifting `table_numerical` Recall@5 from **80.0% → 88.6%** (+8.6 pp) and eliminating all false abstentions in that bucket.
- **Trade-off observed:** `q105` (*"NVIDIA's exact Q1 FY2028 revenue guidance"*) also triggered the fallback and scored `0.523` at the retrieval gate (above `0.45`), so the LLM grounding prompt is responsible for refusing unsupported future guidance.

### 2. Parsing Errors (PDF Table Extraction)
- **Split multi-line row labels (`q053`, `q054`, `q064`, `q066`):** `q053`/`q054` (NVIDIA R&D expense, scores `0.978`/`0.968`), `q064` (Apple total assets, score `0.993`), and `q066` (Apple D&A, score `0.951`) retrieved high-scoring financial statement pages whose extracted row formatting did not match the exact evidence keyword check. In `AAPL_10K_2025.pdf` (p. 63) and `NVDA_10K_2025.pdf` (p. 89), PyMuPDF `find_tables()` occasionally splits wrapped labels (e.g., `"Research and development"` -> `"Resear"` + `"ch"`).
- **Multi-column currency symbol alignment:** `$` symbols are sometimes parsed into a separate narrow column before the numeric value (`| Revenue | $ | 215,938 |`).

### 3. Retrieval & Keyword-Match Misses
- **Date / narrative lookups (`q004`, `q005`, `q007`):** High rerank scores (`0.889`–`0.991`) indicate the reranker found topically relevant pages, but the exact target wording/page fell outside top-5.
- **Cross-company comparisons (`q100`):** *"Compare NVIDIA's FY2025 R&D expense ($12,914M) with Microsoft's FY2025 R&D expense ($32,488M)."* (`score=0.494`) disables single-ticker filtering, so chunks from both companies compete for the same 5 slots.

### 4. Abstention Gate Boundary Sensitivity
- **Unanswerable retrieval-gate misses (`q105`, `score=0.523`; `q118`, `score=0.924`):** Near-domain unanswerable queries share strong lexical/semantic overlap with real 10-K sections (OpenAI partnership cash flows for `q118`, NVIDIA revenue tables for `q105`).
- **Near-threshold false abstentions (`q025`, `score=0.420`; `q090`, `score=0.441`):** Both had `recall@5 = 1.0` (the right evidence *was* in top-5) yet fell just below the `0.45` cutoff.
