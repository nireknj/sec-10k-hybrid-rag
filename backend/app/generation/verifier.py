"""Post-processing citation verifier mapping [n] markers to retrieved chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.models import Citation, RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d+)\]")


def verify_citations(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[str, list[Citation], list[int]]:
    """Verify every [n] in `answer` exists in `retrieved_chunks` and map to Citation objects.

    Returns (cleaned_answer, valid_citations, invalid_ids).
    """
    max_idx = len(retrieved_chunks)
    seen_valid: list[int] = []
    invalid_ids: list[int] = []

    for match in _CITATION_RE.finditer(answer):
        idx = int(match.group(1))
        if 1 <= idx <= max_idx:
            if idx not in seen_valid:
                seen_valid.append(idx)
        elif idx not in invalid_ids:
            invalid_ids.append(idx)

    # Strip invalid out-of-range citation markers from the final answer
    def _replace_invalid(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        return m.group(0) if 1 <= idx <= max_idx else ""

    cleaned_answer = _CITATION_RE.sub(_replace_invalid, answer)
    cleaned_answer = re.sub(r" {2,}", " ", cleaned_answer).strip()

    citations: list[Citation] = []
    for idx in seen_valid:
        chunk = retrieved_chunks[idx - 1].chunk
        meta = chunk.metadata
        snippet = chunk.text if len(chunk.text) <= 600 else chunk.text[:597] + "..."
        citations.append(
            Citation(
                index=idx,
                chunk_id=meta.chunk_id,
                company=meta.company,
                ticker=meta.ticker,
                fiscal_year=meta.fiscal_year,
                section=meta.section,
                page_number=meta.page_number,
                snippet=snippet,
                is_table=meta.is_table,
            )
        )

    return cleaned_answer, citations, invalid_ids
