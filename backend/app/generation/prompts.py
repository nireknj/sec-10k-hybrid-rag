"""Grounded generation prompts enforcing strict inline citations."""

from __future__ import annotations

from collections.abc import Sequence

from app.models import RetrievedChunk

SYSTEM_PROMPT = """You are a precise SEC financial filing analyst.
Answer the user's question using ONLY the provided numbered context passages from SEC 10-K filings.

Rules:
1. Every factual or numerical claim MUST include an inline citation like [1] or [2]
   matching the passage numbers.
2. Never invent numbers, dates, percentages, or facts not explicitly present in the passages.
3. If the passages do not contain enough information to answer the question, respond with exactly:
I cannot verify this from the indexed filings.
4. Keep answers concise, accurate, and clearly structured."""


def format_context_prompt(query: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered passages [1]..[k] for the LLM."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        meta = item.chunk.metadata
        header = (
            f"[{idx}] {meta.company} ({meta.ticker}) | FY{meta.fiscal_year} | "
            f"{meta.section} | Page {meta.page_number}"
        )
        blocks.append(f"{header}\n{item.chunk.text}")
    context = "\n\n---\n\n".join(blocks)
    return f"Context Passages:\n{context}\n\nQuestion: {query}\n\nAnswer:"
