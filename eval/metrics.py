"""Deterministic retrieval, abstention, citation, and latency metrics."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from app.models import Citation, RetrievedChunk


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _chunk_matches_evidence(
    hit: RetrievedChunk,
    evidence_keywords: Sequence[str],
    expected_tickers: Sequence[str],
    expected_pages: Sequence[int],
) -> bool:
    meta = hit.chunk.metadata
    if expected_tickers and meta.ticker.upper() not in {t.upper() for t in expected_tickers}:
        return False
    if expected_pages and meta.page_number in expected_pages:
        return True
    norm_text = _normalize(hit.chunk.text)
    return any(_normalize(kw) in norm_text for kw in evidence_keywords if kw.strip())


def recall_at_k(
    hits: Sequence[RetrievedChunk],
    evidence_keywords: Sequence[str],
    expected_tickers: Sequence[str],
    expected_pages: Sequence[int] = (),
    k: int = 5,
) -> float:
    """Return 1.0 if at least one of the top-k hits contains expected evidence."""
    for hit in hits[:k]:
        if _chunk_matches_evidence(hit, evidence_keywords, expected_tickers, expected_pages):
            return 1.0
    return 0.0


def mrr_at_k(
    hits: Sequence[RetrievedChunk],
    evidence_keywords: Sequence[str],
    expected_tickers: Sequence[str],
    expected_pages: Sequence[int] = (),
    k: int = 5,
) -> float:
    """Return 1 / rank of the first relevant hit in top-k, or 0.0."""
    for rank, hit in enumerate(hits[:k], start=1):
        if _chunk_matches_evidence(hit, evidence_keywords, expected_tickers, expected_pages):
            return 1.0 / rank
    return 0.0


def abstention_accuracy(abstained: bool, is_unanswerable: bool) -> float:
    """Return 1.0 if abstention decision matches ground truth."""
    return 1.0 if abstained == is_unanswerable else 0.0


def citation_precision(
    citations: Sequence[Citation],
    retrieved_hits: Sequence[RetrievedChunk],
    evidence_keywords: Sequence[str],
) -> float | None:
    """Return fraction of emitted citations that map to valid supporting chunks."""
    if not citations:
        return None
    valid_ids = {h.chunk.metadata.chunk_id for h in retrieved_hits}
    supported = 0
    for cit in citations:
        if cit.chunk_id not in valid_ids:
            continue
        norm_snippet = _normalize(cit.snippet)
        if not evidence_keywords or any(
            _normalize(kw) in norm_snippet for kw in evidence_keywords if kw.strip()
        ):
            supported += 1
    return supported / len(citations)


def p95_latency_ms(latencies: Sequence[float]) -> float:
    """Compute 95th percentile latency in milliseconds."""
    if not latencies:
        return 0.0
    return float(np.percentile(list(latencies), 95))


def estimate_cost_per_1k(
    total_input_tokens: int,
    total_output_tokens: int,
    num_queries: int,
    input_price_per_1m: float = 0.15,
    output_price_per_1m: float = 0.60,
) -> float:
    """Estimate USD cost per 1,000 queries based on Gemini Flash token pricing."""
    if num_queries <= 0:
        return 0.0
    total_cost = (
        (total_input_tokens / 1_000_000.0) * input_price_per_1m
        + (total_output_tokens / 1_000_000.0) * output_price_per_1m
    )
    return (total_cost / num_queries) * 1000.0
