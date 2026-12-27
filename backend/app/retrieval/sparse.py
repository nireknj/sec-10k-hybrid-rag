"""Sparse BM25 index with metadata filtering."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from app.models import DocumentChunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?", re.IGNORECASE)


def tokenize_financial(text: str) -> list[str]:
    """Tokenize text while preserving financial numbers and ticker symbols."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Index:
    """In-memory BM25 index over DocumentChunk objects."""

    def __init__(self, chunks: Sequence[DocumentChunk] = ()) -> None:
        self._chunks: list[DocumentChunk] = list(chunks)
        self._tokenized: list[list[str]] = [tokenize_financial(c.text) for c in self._chunks]
        self._bm25: BM25Okapi | None = (
            BM25Okapi(self._tokenized) if self._tokenized else None
        )

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return
        self._chunks.extend(chunks)
        self._tokenized.extend(tokenize_financial(c.text) for c in chunks)
        self._bm25 = BM25Okapi(self._tokenized)

    def search(
        self,
        query: str,
        top_k: int = 20,
        ticker: str | None = None,
        fiscal_year: int | None = None,
    ) -> list[RetrievedChunk]:
        if self._bm25 is None or not self._chunks:
            return []
        q_tokens = tokenize_financial(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)

        ticker_upper = ticker.upper() if ticker else None
        scored_indices: list[tuple[int, float]] = []
        for idx, score in enumerate(scores):
            meta = self._chunks[idx].metadata
            if ticker_upper and meta.ticker.upper() != ticker_upper:
                continue
            if fiscal_year is not None and meta.fiscal_year != fiscal_year:
                continue
            if score > 0.0:
                scored_indices.append((idx, float(score)))

        scored_indices.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=score,
                source="sparse",
            )
            for idx, score in scored_indices[:top_k]
        ]
