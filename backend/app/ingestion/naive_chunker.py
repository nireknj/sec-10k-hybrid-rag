"""v1 Naive Chunker: fixed-size token window over raw PDF text (baseline)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from app.models import ChunkMetadata, DocumentChunk


def _stable_chunk_id(ticker: str, fiscal_year: int, version: str, idx: int, text: str) -> str:
    raw = f"{ticker}:{fiscal_year}:{version}:{idx}:{text[:64]}".encode()
    digest = hashlib.sha1(raw).hexdigest()[:12]
    return f"{ticker}_{fiscal_year}_{version}_{idx}_{digest}"


def chunk_pdf_naive(
    pdf_path: Path,
    company: str,
    ticker: str,
    fiscal_year: int,
    chunk_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[DocumentChunk]:
    """Extract raw PDF text and split into fixed ~512-token windows without table awareness."""
    doc = pymupdf.open(str(pdf_path))
    page_tokens: list[tuple[str, int]] = []
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = page.get_text("text")
            for tok in text.split():
                page_tokens.append((tok, page_idx + 1))
    finally:
        doc.close()

    if not page_tokens:
        return []

    chunks: list[DocumentChunk] = []
    step = max(1, chunk_tokens - overlap_tokens)
    for chunk_idx, start in enumerate(range(0, len(page_tokens), step)):
        window = page_tokens[start : start + chunk_tokens]
        if not window:
            break
        text = " ".join(tok for tok, _ in window)
        page_num = window[0][1]
        chunks.append(
            DocumentChunk(
                text=text,
                metadata=ChunkMetadata(
                    chunk_id=_stable_chunk_id(ticker, fiscal_year, "v1", chunk_idx, text),
                    company=company,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    section="General",
                    page_number=page_num,
                    is_table=False,
                ),
            )
        )
        if start + chunk_tokens >= len(page_tokens):
            break
    return chunks
