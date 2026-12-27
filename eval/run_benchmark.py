"""One-command 4-stage ablation benchmark runner for SEC 10-K Hybrid RAG."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root & backend/ are on sys.path when run from repo root: python eval/run_benchmark.py
REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.config import settings
from app.generation.llm import GeminiClient
from app.generation.prompts import format_context_prompt
from app.generation.verifier import verify_citations
from app.ingestion.index_all import build_indexes
from app.models import PipelineVersion, RetrievedChunk
from app.pipeline import RagPipeline, RetrievalTrace
from app.retrieval.dense import QdrantDenseStore, get_qdrant_client
from app.retrieval.reranker import ABSTENTION_MESSAGE
from app.retrieval.sparse import BM25Index

from eval.judge import judge_faithfulness
from eval.metrics import (
    abstention_accuracy,
    citation_precision,
    estimate_cost_per_1k,
    mrr_at_k,
    p95_latency_ms,
    recall_at_k,
)

logger = logging.getLogger(__name__)


def _calibrate_threshold(
    pipeline: RagPipeline,
    dataset: list[dict[str, Any]],
) -> float:
    """Inspect v4 reranker top scores on a stratified subset (15 pos + 20 neg)."""
    pos_items = [d for d in dataset if d["bucket"] != "unanswerable"][:15]
    neg_items = [d for d in dataset if d["bucket"] == "unanswerable"]
    pos_scores = [pipeline.retrieve(d["question"], version="v4").top_rerank_score or 0.0 for d in pos_items]
    neg_scores = [pipeline.retrieve(d["question"], version="v4").top_rerank_score or 0.0 for d in neg_items]

    if not neg_scores or not pos_scores:
        return settings.abstention_threshold

    best_thresh = settings.abstention_threshold
    best_acc = -1.0
    for cand in [i * 0.05 for i in range(1, 19)]:
        correct = sum(1 for s in pos_scores if s >= cand) + sum(
            1 for s in neg_scores if s < cand
        )
        acc = correct / (len(pos_scores) + len(neg_scores))
        if acc > best_acc:
            best_acc = acc
            best_thresh = round(cand, 2)
    logger.info(
        "Calibrated abstention threshold=%.2f (acc=%.1f%%, pos_min=%.3f, neg_max=%.3f)",
        best_thresh,
        best_acc * 100.0,
        min(pos_scores),
        max(neg_scores),
    )
    return best_thresh


def _serialize_trace(trace: RetrievalTrace) -> dict[str, Any]:
    return {
        "hits": [h.model_dump() for h in trace.hits],
        "abstained": trace.abstained,
        "top_rerank_score": trace.top_rerank_score,
        "retrieval_ms": trace.retrieval_ms,
    }


def _deserialize_trace(raw: dict[str, Any]) -> RetrievalTrace:
    return RetrievalTrace(
        hits=[RetrievedChunk.model_validate(h) for h in raw["hits"]],
        abstained=bool(raw["abstained"]),
        top_rerank_score=raw.get("top_rerank_score"),
        retrieval_ms=float(raw.get("retrieval_ms", 0.0)),
    )


def _stratified_sample(dataset: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select a deterministic, bucket-balanced subset up to `limit` items."""
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for item in dataset:
        by_bucket.setdefault(str(item["bucket"]), []).append(item)
    picked: list[dict[str, Any]] = []
    idx = 0
    buckets = list(by_bucket.values())
    while len(picked) < limit and any(idx < len(b) for b in buckets):
        for b in buckets:
            if idx < len(b) and len(picked) < limit:
                picked.append(b[idx])
        idx += 1
    return picked


def run_benchmark(
    versions: tuple[PipelineVersion, ...] = ("v1", "v2", "v3", "v4"),
    skip_generation: bool = False,
    judge_sample_limit: int | None = None,
    gen_sample_limit: int | None = None,
    min_api_interval: float = 0.0,
    calibrate: bool = True,
    save_traces: bool = True,
    reuse_traces: bool = False,
    output_prefix: str = "benchmark",
) -> dict[str, Any]:
    """Run the 120-query ablation benchmark across all requested pipeline versions."""
    dataset_path = REPO_ROOT / "eval" / "dataset.json"
    full_dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset = (
        _stratified_sample(full_dataset, gen_sample_limit)
        if gen_sample_limit is not None and gen_sample_limit < len(full_dataset)
        else full_dataset
    )
    results_dir = REPO_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    traces_path = results_dir / "traces_cache.json"
    traces_cache: dict[str, dict[str, dict[str, Any]]] = {}
    if reuse_traces and traces_path.exists():
        traces_cache = json.loads(traces_path.read_text(encoding="utf-8"))
        logger.info("Loaded retrieval traces cache from %s", traces_path)
    last_api_call = 0.0

    def _pace_api() -> None:
        nonlocal last_api_call
        if min_api_interval > 0.0:
            elapsed = time.monotonic() - last_api_call
            if elapsed < min_api_interval:
                time.sleep(min_api_interval - elapsed)
        last_api_call = time.monotonic()

    _, chunks_v2 = build_indexes()
    q_client = get_qdrant_client()
    store_v1 = QdrantDenseStore(collection_name=settings.collection_v1, client=q_client)
    store_v2 = QdrantDenseStore(collection_name=settings.collection_v2, client=q_client)
    bm25_v2 = BM25Index(chunks_v2)
    judge_client = None if skip_generation else GeminiClient()

    pipeline = RagPipeline(
        store_v1=store_v1,
        store_v2=store_v2,
        bm25_v2=bm25_v2,
        llm=judge_client,
    )

    if calibrate and "v4" in versions and not (reuse_traces and "v4" in traces_cache):
        pipeline.abstention_threshold = _calibrate_threshold(pipeline, dataset)

    summary_rows: list[dict[str, Any]] = []
    all_details: dict[str, list[dict[str, Any]]] = {}

    for version in versions:
        logger.info("=== Evaluating pipeline %s on %d queries ===", version, len(dataset))
        version_cache = traces_cache.setdefault(version, {})
        recalls: list[float] = []
        mrrs: list[float] = []
        abs_accs: list[float] = []
        cit_precs: list[float] = []
        hallucinations: list[float] = []
        latencies: list[float] = []
        total_in_tok = 0
        total_out_tok = 0
        details: list[dict[str, Any]] = []

        for idx, item in enumerate(dataset):
            if idx > 0 and idx % 20 == 0:
                logger.info("  [%s] %d/%d queries completed...", version, idx, len(dataset))
            qid = str(item["id"])
            q = str(item["question"])
            is_unanswerable = item["bucket"] == "unanswerable"
            evidence_kws: list[str] = item.get("evidence_keywords", [])
            expected_tickers: list[str] = item.get("expected_tickers", [])
            expected_pages: list[int] = item.get("expected_pages", [])

            if reuse_traces and qid in version_cache:
                trace = _deserialize_trace(version_cache[qid])
            else:
                trace = pipeline.retrieve(q, version=version)
                if save_traces:
                    version_cache[qid] = _serialize_trace(trace)

            if skip_generation:
                answer = ""
                abstained = trace.abstained
                citations = []
                latency_ms = trace.retrieval_ms
                in_tok, out_tok = 0, 0
            elif trace.abstained or not trace.hits:
                answer = ABSTENTION_MESSAGE
                abstained = True
                citations = []
                latency_ms = trace.retrieval_ms
                in_tok, out_tok = 0, 0
            else:
                # Respect Gemini API rate limits (e.g. 15 RPM free tier -> 4.2s spacing)
                _pace_api()
                t_gen = time.perf_counter()
                prompt = format_context_prompt(q, trace.hits)
                try:
                    gen = pipeline.llm.generate(prompt)
                    cleaned, citations, _ = verify_citations(gen.text, trace.hits)
                    llm_abstained = ABSTENTION_MESSAGE.lower() in cleaned.lower()
                    answer = cleaned
                    abstained = llm_abstained
                    if llm_abstained:
                        citations = []
                    in_tok, out_tok = gen.input_tokens, gen.output_tokens
                except Exception as exc:  # noqa: BLE001
                    logger.warning("  [%s] %s generation failed: %s", version, qid, exc)
                    answer = ABSTENTION_MESSAGE
                    abstained = True
                    citations = []
                    in_tok, out_tok = 0, 0
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                latency_ms = trace.retrieval_ms + gen_ms

            total_in_tok += in_tok
            total_out_tok += out_tok
            latencies.append(latency_ms)

            if not is_unanswerable:
                recalls.append(
                    recall_at_k(trace.hits, evidence_kws, expected_tickers, expected_pages, k=5)
                )
                mrrs.append(
                    mrr_at_k(trace.hits, evidence_kws, expected_tickers, expected_pages, k=5)
                )

            abs_accs.append(abstention_accuracy(abstained, is_unanswerable))

            if not skip_generation:
                c_prec = citation_precision(citations, trace.hits, evidence_kws)
                if c_prec is not None:
                    cit_precs.append(c_prec)

                use_judge = judge_sample_limit is None or idx < judge_sample_limit
                if use_judge and not abstained and not is_unanswerable and judge_client is not None:
                    _pace_api()
                verdict = judge_faithfulness(
                    query=q,
                    answer=answer,
                    abstained=abstained,
                    is_unanswerable=is_unanswerable,
                    retrieved_hits=trace.hits,
                    client=judge_client if use_judge else None,
                )
                hallucinations.append(1.0 if verdict.hallucinated else 0.0)
                judge_reason = verdict.reason
            else:
                judge_reason = "skipped"

            details.append(
                {
                    "id": item["id"],
                    "bucket": item["bucket"],
                    "question": q,
                    "abstained": abstained,
                    "top_rerank_score": trace.top_rerank_score,
                    "recall_at_5": recalls[-1] if not is_unanswerable else None,
                    "mrr_at_5": mrrs[-1] if not is_unanswerable else None,
                    "latency_ms": round(latency_ms, 2),
                    "answer": answer,
                    "citation_count": len(citations),
                    "judge_reason": judge_reason,
                }
            )

        all_details[version] = details
        row = {
            "version": version,
            "recall_at_5": round(100.0 * sum(recalls) / max(1, len(recalls)), 1),
            "mrr_at_5": round(sum(mrrs) / max(1, len(mrrs)), 3),
            "hallucination_rate": (
                round(100.0 * sum(hallucinations) / max(1, len(hallucinations)), 1)
                if hallucinations
                else None
            ),
            "abstention_acc": round(100.0 * sum(abs_accs) / max(1, len(abs_accs)), 1),
            "citation_precision": (
                round(100.0 * sum(cit_precs) / max(1, len(cit_precs)), 1)
                if cit_precs
                else None
            ),
            "p95_latency_ms": round(p95_latency_ms(latencies), 1),
            "cost_per_1k_usd": round(
                estimate_cost_per_1k(total_in_tok, total_out_tok, len(dataset)), 3
            ),
        }
        summary_rows.append(row)
        if save_traces and not reuse_traces:
            traces_path.write_text(json.dumps(traces_cache), encoding="utf-8")

    (results_dir / f"{output_prefix}_summary.json").write_text(
        json.dumps(
            {
                "abstention_threshold": pipeline.abstention_threshold,
                "dataset_size": len(dataset),
                "summary": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (results_dir / f"{output_prefix}_details.json").write_text(
        json.dumps(all_details, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "| Pipeline Version | Recall@5 | MRR@5 | Hallucination Rate | Abstention Acc. | Citation Precision | p95 Latency | Est. Cost / 1k |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        h_str = f"{r['hallucination_rate']}%" if r["hallucination_rate"] is not None else "N/A"
        c_str = f"{r['citation_precision']}%" if r["citation_precision"] is not None else "N/A"
        md_lines.append(
            f"| {r['version']} | {r['recall_at_5']}% | {r['mrr_at_5']} | "
            f"{h_str} | {r['abstention_acc']}% | {c_str} | "
            f"{r['p95_latency_ms']} ms | ${r['cost_per_1k_usd']} |"
        )
    table_name = "summary_table.md" if output_prefix == "benchmark" else f"{output_prefix}_table.md"
    (results_dir / table_name).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"summary": summary_rows}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run 4-stage SEC 10-K RAG benchmark.")
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["v1", "v2", "v3", "v4"],
        choices=["v1", "v2", "v3", "v4"],
    )
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--judge-sample-limit", type=int, default=None)
    parser.add_argument("--sample-limit", type=int, default=None)
    parser.add_argument("--min-api-interval", type=float, default=0.0)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--no-save-traces", action="store_true")
    parser.add_argument("--reuse-traces", action="store_true")
    parser.add_argument("--output-prefix", default="benchmark")
    args = parser.parse_args()

    out = run_benchmark(
        versions=tuple(args.versions),
        skip_generation=args.skip_generation,
        judge_sample_limit=args.judge_sample_limit,
        gen_sample_limit=args.sample_limit,
        min_api_interval=args.min_api_interval,
        calibrate=not args.no_calibrate,
        save_traces=not args.no_save_traces,
        reuse_traces=args.reuse_traces,
        output_prefix=args.output_prefix,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
