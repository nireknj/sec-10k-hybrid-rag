"""Unified RAG pipeline supporting v1..v4 ablation modes and streaming."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

from app.config import settings
from app.generation.llm import GeminiClient, LLMClient
from app.generation.prompts import format_context_prompt
from app.generation.verifier import verify_citations
from app.models import Citation, PipelineVersion, QueryResponse, RetrievedChunk
from app.retrieval.dense import QdrantDenseStore
from app.retrieval.hybrid import extract_query_filters, reciprocal_rank_fusion
from app.retrieval.reranker import (
    ABSTENTION_MESSAGE,
    FastEmbedReranker,
    Reranker,
    rerank_and_gate,
)
from app.retrieval.sparse import BM25Index


@dataclass
class RetrievalTrace:
    """Intermediate retrieval state for evaluation and streaming."""

    hits: list[RetrievedChunk]
    abstained: bool
    top_rerank_score: float | None
    retrieval_ms: float


class RagPipeline:
    """Configurable 4-stage SEC 10-K RAG pipeline (v1 -> v4)."""

    def __init__(
        self,
        store_v1: QdrantDenseStore,
        store_v2: QdrantDenseStore,
        bm25_v2: BM25Index,
        reranker: Reranker | None = None,
        llm: LLMClient | None = None,
        abstention_threshold: float | None = None,
    ) -> None:
        self.store_v1 = store_v1
        self.store_v2 = store_v2
        self.bm25_v2 = bm25_v2
        self.reranker: Reranker = reranker or FastEmbedReranker()
        self.llm: LLMClient = llm or GeminiClient()
        self.abstention_threshold = (
            settings.abstention_threshold
            if abstention_threshold is None
            else abstention_threshold
        )

    def retrieve(
        self,
        query: str,
        version: PipelineVersion = "v4",
        ticker: str | None = None,
        fiscal_year: int | None = None,
    ) -> RetrievalTrace:
        t0 = time.perf_counter()
        auto_ticker, auto_year = extract_query_filters(query)
        eff_ticker = ticker or auto_ticker
        eff_year = fiscal_year or auto_year

        if version == "v1":
            hits = self.store_v1.search(
                query,
                top_k=settings.final_top_k,
                ticker=ticker,
                fiscal_year=fiscal_year,
            )
            return RetrievalTrace(
                hits=hits,
                abstained=False,
                top_rerank_score=None,
                retrieval_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if version == "v2":
            hits = self.store_v2.search(
                query,
                top_k=settings.final_top_k,
                ticker=eff_ticker,
                fiscal_year=eff_year,
            )
            if not hits and fiscal_year is None and eff_year is not None:
                hits = self.store_v2.search(
                    query,
                    top_k=settings.final_top_k,
                    ticker=eff_ticker,
                    fiscal_year=None,
                )
            return RetrievalTrace(
                hits=hits,
                abstained=False,
                top_rerank_score=None,
                retrieval_ms=(time.perf_counter() - t0) * 1000.0,
            )

        dense_hits = self.store_v2.search(
            query,
            top_k=settings.retrieval_top_k,
            ticker=eff_ticker,
            fiscal_year=eff_year,
        )
        sparse_hits = self.bm25_v2.search(
            query,
            top_k=settings.retrieval_top_k,
            ticker=eff_ticker,
            fiscal_year=eff_year,
        )
        if not dense_hits and not sparse_hits and fiscal_year is None and eff_year is not None:
            # Auto-extracted year (e.g. FY2024) may appear as comparative columns in newer 10-Ks.
            dense_hits = self.store_v2.search(
                query,
                top_k=settings.retrieval_top_k,
                ticker=eff_ticker,
                fiscal_year=None,
            )
            sparse_hits = self.bm25_v2.search(
                query,
                top_k=settings.retrieval_top_k,
                ticker=eff_ticker,
                fiscal_year=None,
            )
        fused = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=settings.rrf_k,
            top_k=settings.retrieval_top_k,
        )

        if version == "v3":
            return RetrievalTrace(
                hits=fused[: settings.final_top_k],
                abstained=False,
                top_rerank_score=None,
                retrieval_ms=(time.perf_counter() - t0) * 1000.0,
            )

        reranked, abstained, top_score = rerank_and_gate(
            query,
            fused,
            reranker=self.reranker,
            threshold=self.abstention_threshold,
            top_k=settings.final_top_k,
        )
        return RetrievalTrace(
            hits=reranked,
            abstained=abstained,
            top_rerank_score=top_score,
            retrieval_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def run(
        self,
        query: str,
        version: PipelineVersion = "v4",
        ticker: str | None = None,
        fiscal_year: int | None = None,
    ) -> tuple[QueryResponse, RetrievalTrace, int, int]:
        """Run full retrieval + generation and return (response, trace, in_tok, out_tok)."""
        t0 = time.perf_counter()
        trace = self.retrieve(query, version=version, ticker=ticker, fiscal_year=fiscal_year)

        if trace.abstained or not trace.hits:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return (
                QueryResponse(
                    answer=ABSTENTION_MESSAGE,
                    abstained=True,
                    citations=[],
                    latency_ms=total_ms,
                    top_rerank_score=trace.top_rerank_score,
                ),
                trace,
                0,
                0,
            )

        prompt = format_context_prompt(query, trace.hits)
        gen = self.llm.generate(prompt)
        cleaned, citations, _ = verify_citations(gen.text, trace.hits)
        llm_abstained = ABSTENTION_MESSAGE.lower() in cleaned.lower()
        total_ms = (time.perf_counter() - t0) * 1000.0

        return (
            QueryResponse(
                answer=cleaned,
                abstained=llm_abstained,
                citations=[] if llm_abstained else citations,
                latency_ms=total_ms,
                top_rerank_score=trace.top_rerank_score,
            ),
            trace,
            gen.input_tokens,
            gen.output_tokens,
        )

    def stream_tokens(
        self,
        query: str,
        trace: RetrievalTrace,
    ) -> tuple[Iterator[str], list[Citation]]:
        """Return token iterator and candidate citations for SSE streaming."""
        if trace.abstained or not trace.hits:
            return iter([ABSTENTION_MESSAGE]), []
        prompt = format_context_prompt(query, trace.hits)
        all_citations = [
            Citation(
                index=idx,
                chunk_id=h.chunk.metadata.chunk_id,
                company=h.chunk.metadata.company,
                ticker=h.chunk.metadata.ticker,
                fiscal_year=h.chunk.metadata.fiscal_year,
                section=h.chunk.metadata.section,
                page_number=h.chunk.metadata.page_number,
                snippet=(
                    h.chunk.text
                    if len(h.chunk.text) <= 600
                    else h.chunk.text[:597] + "..."
                ),
                is_table=h.chunk.metadata.is_table,
            )
            for idx, h in enumerate(trace.hits, start=1)
        ]
        return self.llm.stream_generate(prompt), all_citations
