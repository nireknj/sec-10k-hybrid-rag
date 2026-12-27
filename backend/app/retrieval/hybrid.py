"""Reciprocal Rank Fusion (RRF) and query metadata filter extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.models import DocumentChunk, RetrievedChunk

_COMPANY_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:nvidia|nvda)\b", re.IGNORECASE), "NVDA"),
    (re.compile(r"\b(?:apple|aapl)\b", re.IGNORECASE), "AAPL"),
    (re.compile(r"\b(?:microsoft|msft)\b", re.IGNORECASE), "MSFT"),
)
_YEAR_RE = re.compile(r"\b(?:fy\s*)?(202[0-9])\b", re.IGNORECASE)


def extract_query_filters(query: str) -> tuple[str | None, int | None]:
    """Detect single-company ticker and single fiscal year if unambiguously named."""
    matched_tickers = [ticker for pattern, ticker in _COMPANY_ALIASES if pattern.search(query)]
    ticker = matched_tickers[0] if len(matched_tickers) == 1 else None

    matched_years = {int(m.group(1)) for m in _YEAR_RE.finditer(query)}
    fiscal_year = next(iter(matched_years)) if len(matched_years) == 1 else None
    return ticker, fiscal_year


def reciprocal_rank_fusion(
    dense_hits: Sequence[RetrievedChunk],
    sparse_hits: Sequence[RetrievedChunk],
    k: int = 60,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Merge dense and sparse result lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, DocumentChunk] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit.chunk.metadata.chunk_id
        chunks_by_id[cid] = hit.chunk
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, hit in enumerate(sparse_hits, start=1):
        cid = hit.chunk.metadata.chunk_id
        chunks_by_id[cid] = hit.chunk
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [
        RetrievedChunk(chunk=chunks_by_id[cid], score=score, source="hybrid")
        for cid, score in ranked
    ]
